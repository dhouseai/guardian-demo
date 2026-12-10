# component: shared_acs
# role: acs_hook_payload_schema_map
# consumes: specification/acs/v0.1.0/hooks
# produces: HOOK_SCHEMAS, DATA_BEARING, CONTENT_BEARING, schema_for, validate_hook_payload
# db_role: none

"""Which pinned schema validates which method's payload (C-13; ACS-Provenance).

Every hook method in the pinned v0.1.0 set maps to its base schema in
`specification/acs/v0.1.0/hooks/`. The seven data-bearing hooks also have the
strict `*.acs-provenance.json` variant, which restores `provenance` to the
required set (conformance.md "ACS-Provenance"). A session whose producer is
`deterministic` validates against the strict variant (HERA's sessions all
do: the Provenance profile is applicable); a `none` producer against the
base one. Both the client (before it sends) and the Guardian (before it
decides) validate, so a malformed payload is caught on both sides.

`CONTENT_BEARING` is every method that writes a ContextEntry (§8.6): all
steps/* hooks and agbom/*. handshake/hello and system/ping don't (§13)."""

from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.schemas import validate_payload

_BASE = {
    "steps/sessionStart": "session-start",
    "steps/agentTrigger": "agent-trigger",
    "steps/turnStart": "turn-start",
    "steps/userMessage": "user-message",
    "steps/agentResponse": "agent-response",
    "steps/knowledgeRetrieval": "knowledge-retrieval",
    "steps/memoryContextRetrieval": "memory-context-retrieval",
    "steps/memoryStore": "memory-store",
    "steps/toolCallRequest": "tool-call-request",
    "steps/toolCallResult": "tool-call-result",
    "steps/preCompact": "pre-compact",
    "steps/postCompact": "post-compact",
    "steps/subagentStart": "subagent-start",
    "steps/subagentStop": "subagent-stop",
    "steps/turnEnd": "turn-end",
    "steps/sessionEnd": "session-end",
    "steps/skillRegister": "skill-register",
    "steps/skillLoad": "skill-load",
    "steps/skillUnload": "skill-unload",
    "agbom/snapshot": "agbom-snapshot",
    "agbom/changed": "agbom-changed",
    "system/ping": "system-ping",
}
DATA_BEARING = frozenset({
    "steps/userMessage", "steps/agentResponse", "steps/knowledgeRetrieval",
    "steps/memoryContextRetrieval", "steps/memoryStore", "steps/toolCallRequest",
    "steps/toolCallResult",
})
HOOK_SCHEMAS = {method: f"hooks/{name}.json" for method, name in _BASE.items()}
CONTENT_BEARING = frozenset(m for m in HOOK_SCHEMAS if m.startswith(("steps/", "agbom/")))


def schema_for(method: str, *, strict: bool) -> str:
    """The pinned schema path for a method's payload; KeyError if it has none."""
    name = HOOK_SCHEMAS[method]
    if strict and method in DATA_BEARING:
        return name.replace(".json", ".acs-provenance.json")
    return name


def validate_hook_payload(method: str, payload, *, strict: bool) -> None:
    """AcsError("payload.schema") (-32602) unless payload is valid for method."""
    try:
        name = schema_for(method, strict=strict)
    except KeyError:
        raise AcsError("payload.no_schema") from None
    validate_payload(name, payload)
