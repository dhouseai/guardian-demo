# component: shared_acs_client
# role: acs_client_hera_decision_record
# consumes: none
# produces: AuditLog, audit_log, NullAudit
# db_role: append_only_jsonl

"""HERA's own record of every guarded decision and failure (F16-T08; X-07;
C-07, C-44, S-04, S-08; Control Matrix §3 "Audit").

One JSON line per event in `<audit_dir>/acs-audit-<UTC date>.jsonl`: the
time, the ACS session and request ids, the HERA operation and its class,
the method, the outcome (the Guardian's decision: allow, modify, deny, defer
or ask; `client_refused` when the client then refused it, S-04; `failure` for
no usable decision; `refused_start` for a refused handshake), a fixed reason
code (for `client_refused`: invalid_modifications, modify_not_applicable,
ask_without_approver or defer_expired), the fallback taken (always
`none`: under `deny` nothing proceeds without a decision, so C-44's "every
proceed without a decision" set is empty), the published chain_hash. **No
content, no secrets, no reasoning text** (P13): no query, answer, memory,
key, signature or Guardian message. This is where hook-path decision
failures are monitored (S-08; a ping proves nothing about enforcement), and
where the chain heads the client saw are kept for published-head
validation (`python -m guardian.acs_guardian verify-chain --heads`).

The sink is the one degrade-safe operation (classes.py): a failed write is
logged and counted (`failures`), never raised, so it can't change the
decision it records (FC12).

`audit_log(directory)` is the process's one AuditLog per directory, so its
lock serialises every turn's appends to the same daily file (concurrent
turns' lines never interleave; review §I.20.13 R2-9)."""

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)
FIELDS = ("session_id", "request_id", "operation", "op_class", "method", "outcome", "reason",
          "chain_hash", "tenant_id")


class AuditLog:
    def __init__(self, directory: Path):
        self._directory = Path(directory)
        self._lock = threading.Lock()
        self.failures = 0

    def record(self, **fields) -> None:
        now = datetime.now(timezone.utc)
        line = {"ts": now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z", "fallback": "none"}
        line.update({name: fields[name] for name in FIELDS if fields.get(name) is not None})
        try:
            text = json.dumps(line, sort_keys=True)
            with self._lock:
                self._directory.mkdir(parents=True, exist_ok=True)
                path = self._directory / f"acs-audit-{now:%Y-%m-%d}.jsonl"
                with path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(text + "\n")
        except Exception as exc:  # degrade-safe: recorded as missing, never raised
            self.failures += 1
            logger.error("ACS audit record lost (%s): %s %s", type(exc).__name__,
                         fields.get("operation"), fields.get("outcome"))


_LOGS: dict = {}
_LOGS_LOCK = threading.Lock()


def audit_log(directory) -> AuditLog:
    key = str(Path(directory).resolve())
    with _LOGS_LOCK:
        found = _LOGS.get(key)
        if found is None:
            found = _LOGS[key] = AuditLog(Path(directory))
        return found


class NullAudit:
    failures = 0

    def record(self, **fields) -> None:
        pass
