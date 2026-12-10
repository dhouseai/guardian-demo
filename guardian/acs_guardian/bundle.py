# component: acs_guardian
# role: acs_guardian_hera_baseline_policy_bundle
# consumes: none
# produces: BundleConfig, POLICY_ID, POLICY_VERSION, HERA_METHODS, CONTROL_ARGUMENTS,
#           INGESTION_TOOL, MODEL_TOOLS, TRUSTED_ONLY_STORES, SECRET_PATTERNS
# db_role: none

"""The HERA baseline policy bundle (F16-T05): the facts the deterministic
policy layer (§12.1; no agent layer, §12.2 optional) reads. Everything here
is data; the rules are in policy_*.py.

AD-7 as settled (the user's F16 brief): IBAC and provenance-driven
information-flow enforcement, composed (§6.2); neither replaces the other.
- **IBAC.** sessionStart fixes Intent.parsed: capability tuples
  (tool, operation, resource) that HERA's client derives in code from the
  server-resolved identity (JWT capability scope) and the session's own
  resources. Every tool request and memory write must match one.
- **Information flow.** Provenance on every data-bearing field
  (ACS-Provenance); trust derived in policy (§7.1, §7.2). Control
  arguments (which data, which resource, what to ask) must be trusted;
  untrusted (retrieved or model-derived) data may be carried as a tool's
  data argument but can't steer it, and can't enter a trusted-only store.

Resources are URIs (§11, which is therefore applicable), built by
guardian/shared/acs/resources.py for both parties. An Intent naming a resource
outside its own identity's scope (`resources.in_scope`) is refused at
sessionStart: cross-tenant and cross-user isolation in Guardian policy, on
top of HERA's native ownership checks."""

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

POLICY_ID = "guardian-baseline"
POLICY_VERSION = "1"
HERA_METHODS = frozenset({
    "steps/sessionStart", "steps/turnStart", "steps/userMessage", "steps/toolCallRequest",
    "steps/toolCallResult", "steps/knowledgeRetrieval", "steps/memoryContextRetrieval",
    "steps/memoryStore", "steps/agentResponse", "steps/turnEnd", "steps/sessionEnd",
    "agbom/snapshot", "agbom/changed",
})
# The four tables below are HERA's tool map: BundleConfig's defaults (D-1b).
# Arguments that decide what a tool does or touches: their lineage must be trusted.
CONTROL_ARGUMENTS = MappingProxyType({
    "text_search": frozenset({"query", "resource"}),
    "summarize": frozenset({"query", "resource"}),
    "user_memory": frozenset({"resource"}),
    "atdp_trajectory": frozenset({"resource", "after_event_id"}),
})
# An ingestion hook needs an allowed request for this tool earlier in the turn.
INGESTION_TOOL = MappingProxyType({
    "steps/knowledgeRetrieval": "text_search",
    "steps/memoryContextRetrieval": "user_memory",
})
# A tool whose result is model output, and the AgBOM component that model must be.
MODEL_TOOLS = MappingProxyType({"summarize": "urn:hera:model:worker"})
# Persistent stores later read back as context: untrusted lineage needs an approver.
TRUSTED_ONLY_STORES = frozenset({"user_memory"})
# The hooks an ingestion_tool key may name: a toolCallResult keeps its own,
# stricter request binding (policy_ibac.check_ingestion).
_INGESTION_HOOKS = frozenset({"steps/knowledgeRetrieval", "steps/memoryContextRetrieval"})
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
)


def _text(value) -> bool:
    return type(value) is str and bool(value)


def _names(value) -> bool:
    return type(value) is frozenset and all(_text(item) for item in value)


def _table(value, name: str, valid_key, valid_value) -> MappingProxyType:
    """A read-only copy of a tool-map table, so a caller's dict can't change it."""
    if not isinstance(value, Mapping) or not all(
            valid_key(key) and valid_value(item) for key, item in value.items()):
        raise ValueError(f"{name} has a key or value of the wrong type")
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class BundleConfig:
    """Deployment values for the bundle. `allowed_model_digests` None means
    no allowlist (any model not banned); an empty set allows none.
    The tool map (`control_arguments`, `ingestion_tool`, `model_tools`,
    `trusted_only_stores`) defaults to HERA's, which the kept query path
    sends; `policy_id` and `policy_version` name the policy in every
    decision and trace event, so a bundle with another tool map must name
    its own policy (it can't record guardian-baseline). The tables are read-only
    mappings, so the bundle isn't hashable; nothing hashes it.
    `defer_resolution_timeout_ms` is the wait a substituted DEFER asks for:
    0 by default, since HERA has no approver and v0.1 can't deliver a later
    resolution (AD-6), so nothing can resolve it before its deadline.
    `reclaim_idle_s`: when the session table is full, a new handshake ends
    the least recently active session idle at least this long (status
    `reclaimed`, review finding 1), so abandoned turns can't hold the table
    until `session_idle_timeout_s`. A live turn reclaimed while it waits on
    the model fails closed at its next hook (`-32003`), before HERA writes."""

    banned_model_digests: frozenset = frozenset()
    allowed_model_digests: frozenset | None = None
    banned_tools: frozenset = frozenset()
    defer_resolution_timeout_ms: int = 0
    max_defers_per_session: int = 4
    session_idle_timeout_s: float = 900.0
    reclaim_idle_s: float = 60.0
    policy_id: str = POLICY_ID
    policy_version: str = POLICY_VERSION
    control_arguments: Mapping = CONTROL_ARGUMENTS
    ingestion_tool: Mapping = INGESTION_TOOL
    model_tools: Mapping = MODEL_TOOLS
    trusted_only_stores: frozenset = TRUSTED_ONLY_STORES

    def __post_init__(self):
        for name in ("defer_resolution_timeout_ms", "max_defers_per_session"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        for name in ("session_idle_timeout_s", "reclaim_idle_s"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for name in ("policy_id", "policy_version"):
            if not _text(getattr(self, name)) or not getattr(self, name).isascii():
                raise ValueError(f"{name} must be a non-empty ASCII string")
        tables = {
            "control_arguments": (_text, _names),
            "ingestion_tool": (_INGESTION_HOOKS.__contains__, _text),
            "model_tools": (_text, _text),
        }
        for name, (valid_key, valid_value) in tables.items():
            object.__setattr__(self, name, _table(getattr(self, name), name, valid_key,
                                                  valid_value))
        if not _names(self.trusted_only_stores):
            raise ValueError("trusted_only_stores must be a frozenset of names")
        if self.policy_id == POLICY_ID and not self.has_hera_tool_map():
            raise ValueError(f"a bundle with its own tool map can't be policy {POLICY_ID}")

    def has_hera_tool_map(self) -> bool:
        return (self.control_arguments, self.ingestion_tool, self.model_tools,
                self.trusted_only_stores) == (CONTROL_ARGUMENTS, INGESTION_TOOL, MODEL_TOOLS,
                                              TRUSTED_ONLY_STORES)
