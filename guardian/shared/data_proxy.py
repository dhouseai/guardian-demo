# component: shared_mimo_hub
# role: agentic_data_proxy_interceptor
# consumes: guardian/shared/user_workspace_pb2.py, guardian/shared/protobuf_verifier.py
# produces: AgenticDataProxy, PIIRedactor
# db_role: posix_atomic_file_backed

"""Two-pass PII redaction and Agentic Data Proxy step interception
(HERA-017-SUB-1).

PIIRedactor is pure text transformation with no I/O — regex scrubbing
(Pass 1) plus keyed-field masking (Pass 2), both stateless per call.
"""

import ast
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from guardian.shared.protobuf_verifier import validate_protobuf_message
from guardian.shared.user_workspace_pb2 import (
    ATDPHeader,
    ATDPStepEvent,
    PIIRedactionReport,
    UserContext,
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b\d{13,16}\b")
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36})\b")
_PHONE_RE = re.compile(r"\+?\d{1,3}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}")

# Order matters: more specific patterns (JWT, API key, SSN, card) must run
# before the looser PHONE pattern, which would otherwise partially match
# already-redacted placeholders or unrelated digit runs inside them.
_PATTERNS = (
    ("JWT", _JWT_RE, "[REDACTED_JWT]"),
    ("API_KEY", _API_KEY_RE, "[REDACTED_API_KEY]"),
    ("EMAIL", _EMAIL_RE, "[REDACTED_EMAIL]"),
    ("SSN", _SSN_RE, "[REDACTED_SSN]"),
    ("CARD", _CARD_RE, "[REDACTED_CARD]"),
    ("PHONE", _PHONE_RE, "[REDACTED_PHONE]"),
)

_SENSITIVE_FIELD_NAMES = {"password", "secret", "access_token", "auth_header", "private_key"}


class PIIRedactor:
    def sanitize_text(self, text: str) -> Tuple[str, Dict]:
        redacted = text
        categories = []
        total_count = 0
        for category, pattern, placeholder in _PATTERNS:
            redacted, count = pattern.subn(placeholder, redacted)
            if count:
                categories.append(category)
                total_count += count
        return redacted, {"items_redacted_count": total_count, "redacted_categories": categories}

    def sanitize_fields(self, fields: Dict) -> Dict:
        """Pass 2: unconditionally masks known-sensitive field names
        regardless of whether their value matched a Pass-1 regex."""
        return {
            key: "[REDACTED_FIELD]" if key in _SENSITIVE_FIELD_NAMES else value
            for key, value in fields.items()
        }

    def redact(self, text: str) -> Tuple[str, Dict]:
        """Both passes, in order: if text parses as a JSON object, Pass 2
        (sanitize_fields) masks its known-sensitive keys first — this
        must run before Pass 1, since a masked value can no longer
        accidentally match one of Pass 1's own regexes and get
        double-reported — then Pass 1 (sanitize_text) regex-scrubs
        whatever text results (the re-serialized JSON, or the original
        text unchanged if it wasn't a JSON object). Every intercept_step
        call site should call this instead of sanitize_text directly —
        calling sanitize_text alone silently skips Pass 2 entirely,
        which is exactly the gap that let unmasked `password`/`secret`/
        etc. fields reach disk before this method existed."""
        working_text = text
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        field_masked_count = 0
        if isinstance(parsed, dict):
            sanitized_fields = self.sanitize_fields(parsed)
            field_masked_count = sum(
                1 for key in parsed if sanitized_fields.get(key) == "[REDACTED_FIELD]"
            )
            working_text = json.dumps(sanitized_fields)
        redacted, report = self.sanitize_text(working_text)
        if field_masked_count:
            report = {
                "items_redacted_count": report["items_redacted_count"] + field_masked_count,
                "redacted_categories": sorted(set(report["redacted_categories"]) | {"FIELD"}),
            }
        return redacted, report


def _referenced_names(action_payload: str) -> List[str]:
    """All function-call names and imported module names referenced by a
    parsed Python source snippet — the real syntax-tree walk this
    capability check verifies against permitted_tools, not a
    self-reported action list (name-membership only, not a full Datalog
    derivation)."""
    tree = ast.parse(action_payload)
    names: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.append(func.id)
            elif isinstance(func, ast.Attribute):
                names.append(func.attr)
                if isinstance(func.value, ast.Name):
                    names.append(func.value.id)
        elif isinstance(node, ast.Import):
            names.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module.split(".")[0])
    return names


class AgenticDataProxy:
    def __init__(self, redis_client: Optional[Any] = None, workspace_root: Optional[Path] = None):
        self.redis_client = redis_client
        default_root = Path(__file__).resolve().parents[2]
        self._workspace_root = Path(workspace_root) if workspace_root is not None else default_root
        self._redactor = PIIRedactor()

    def intercept_step(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        model_id: str,
        step_number: int,
        observation_raw: str,
        hidden_thought: str,
        action_name: str,
        action_payload: str,
        action_outcome: str,
        scalar_reward: float,
        permitted_tools: List[str],
        provenance=None,
    ) -> dict:
        # provenance: a model-backed step's model_host ExecutionProvenance
        # (Phase 3 S7), carried in the frozen schema's metadata_json; model_id
        # keeps its meaning. Steps no model produced pass none.
        metadata_json = provenance.atdp_metadata_json() if provenance is not None else ""
        # Idempotent re-check: a caller that already called
        # audit_capabilities() up front (e.g. query_pipeline.py, so it can
        # reject BEFORE running the tool and BEFORE any other logger
        # persists this step) still gets it re-verified here, so
        # intercept_step alone is always a complete, safe-to-call-standalone
        # gate too.
        self.audit_capabilities(action_payload, permitted_tools)

        observation_redacted, obs_report = self._redactor.redact(observation_raw)
        hidden_thought_redacted, thought_report = self._redactor.redact(hidden_thought)
        action_payload_redacted, payload_report = self._redactor.redact(action_payload)
        total_redacted = (
            obs_report["items_redacted_count"]
            + thought_report["items_redacted_count"]
            + payload_report["items_redacted_count"]
        )
        categories = sorted(
            set(
                obs_report["redacted_categories"]
                + thought_report["redacted_categories"]
                + payload_report["redacted_categories"]
            )
        )

        event_id = uuid.uuid4().hex
        timestamp_epoch_ms = int(time.time() * 1000)
        header = ATDPHeader(
            trajectory_id=event_id,
            context=UserContext(user_id=user_id, tenant_id=tenant_id, session_id=session_id),
            model_id=model_id,
            timestamp_epoch_ms=timestamp_epoch_ms,
            pii_redacted=total_redacted > 0,
        )
        event = ATDPStepEvent(
            header=header,
            step_number=step_number,
            observation_raw=observation_raw,
            observation_redacted=observation_redacted,
            hidden_thought=hidden_thought_redacted,
            action_name=action_name,
            action_payload_json=action_payload_redacted,
            action_outcome_json=action_outcome,
            scalar_reward=scalar_reward,
            metadata_json=metadata_json,
            redaction_report=PIIRedactionReport(
                items_redacted_count=total_redacted, redacted_categories=categories
            ),
        )
        validate_protobuf_message(event)

        trajectory_path = self._trajectory_path(tenant_id, user_id, session_id)
        record = {
            "event_id": event_id,
            "step_number": step_number,
            "model_id": model_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "session_id": session_id,
            "observation_redacted": observation_redacted,
            "hidden_thought": hidden_thought_redacted,
            "action_name": action_name,
            "action_payload_json": action_payload_redacted,
            "action_outcome_json": action_outcome,
            "scalar_reward": scalar_reward,
            "timestamp_epoch_ms": timestamp_epoch_ms,
            "pii_redacted": total_redacted > 0,
            "redaction_report": {
                "items_redacted_count": total_redacted,
                "redacted_categories": categories,
            },
        }
        if metadata_json:  # a step without provenance is written exactly as before
            record["metadata_json"] = metadata_json
        self._append_atomic(trajectory_path, record)
        return {"status": "logged", "event_id": event_id, "trajectory_path": str(trajectory_path)}

    @staticmethod
    def audit_capabilities(action_payload: str, permitted_tools: List[str]) -> None:
        """Zero-trust capability gate: raises PermissionError if
        action_payload references anything outside permitted_tools, OR if
        action_payload can't even be parsed as Python. The latter used to
        silently return (fail OPEN) — exactly backwards for a zero-trust
        auditor, which must treat "I couldn't even read this" as
        automatic rejection, not automatic approval. Every exception
        ast.parse can raise for malformed input (SyntaxError for invalid
        syntax, ValueError for embedded NUL bytes, RecursionError for
        pathologically nested input) is
        caught here and converted to PermissionError — not just
        SyntaxError — so every caller of this gate, including
        query_api's single `except PermissionError` handler, sees one
        consistent violation type regardless of which way the payload
        was unparseable."""
        try:
            referenced = _referenced_names(action_payload)
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise PermissionError(
                f"Capability audit rejected unparseable action_payload: {exc}"
            ) from exc
        permitted = set(permitted_tools)
        violations = [name for name in referenced if name and name not in permitted]
        if violations:
            raise PermissionError(
                f"Capability violation: {sorted(set(violations))} "
                f"not in permitted_tools={permitted_tools}"
            )

    def _trajectory_path(self, tenant_id: str, user_id: str, session_id: str) -> Path:
        return (
            self._workspace_root
            / "memory"
            / "long_term"
            / "tenants"
            / tenant_id
            / "users"
            / user_id
            / "trajectories"
            / f"trajectory_{session_id}.jsonl"
        )

    @staticmethod
    def _append_atomic(trajectory_path: Path, record: Dict) -> None:
        """Appends one line in O(1) — earlier lines are never re-read or
        rewritten. Every other atomic-append helper in this repo
        (wiki_writer.append_record, atdp_logger._persist_atomic,
        event_broker's WAL transactions) instead reads the whole existing
        file, concatenates the new record, and rewrites it all via
        tmp-file + os.replace — a deliberate, repo-wide convention for
        audit/wiki logs that are expected to stay small, but one that
        makes a single trajectory's total write cost O(n^2) in its step
        count once a session accumulates many steps, which a per-user
        ATDP trajectory genuinely can over its lifetime. This is a
        considered departure from that convention, not an oversight:
        earlier lines here are never rewritten, so only the newly
        appended line needs crash protection at all, which a single
        write + explicit flush/fsync already gives."""
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        with open(trajectory_path, "a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
