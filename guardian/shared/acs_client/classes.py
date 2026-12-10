# component: shared_acs_client
# role: acs_client_failure_policy_registry
# consumes: none
# produces: OPERATIONS, Operation, classify, FAIL_CLOSED, DEGRADE_SAFE
# db_role: none

"""HERA's per-hook failure-policy extension (F16-T08; Control Matrix §3; Test
Schema §4; X-01 to X-04, X-08). Documented and tested separately from ACS
conformance; it never relaxes the ACS-native postures (startup `refuse`,
`on_decision_failure: deny`).

Every operation the guarded turn performs is named here and classified by
its **effect** (the accepted effect-based hybrid hook mapping, AD-9 as the
user settled it in the F16 brief), before it runs. `classify` refuses an
operation that isn't listed (X-03: "an unclassified operation is denied").
Each entry says which ACS method gates it.

Classes (Test Schema §4) and postures:
- protected_read: memory, corpus and session reads (fail closed: no content
  read, returned or injected without an allow);
- identity_authorization: session start, the user's input entering the
  turn, the turn boundary (fail closed: no model call, no write);
- state_write: trajectory, data-proxy and user-memory writes, each decided
  before any of the turn's writes begins (fail closed: no write, no partial
  write; there is no blanket exemption for framework bookkeeping);
- side_effect: the governed model call over the network (fail closed);
- component_change: the AgBOM snapshot and a served-model change (fail
  closed: no undeclared component acts);
- response_delivery: the answer before any SSE frame (fail closed);
- audit_trace_emission: HERA's own decision record. The only degrade-safe
  class (X-04): it is written after the decision, carries no content, and
  its failure is logged and counted but never turns a deny into an allow or
  an allow into a deny (FC12: enforcement preserved, the evidence recorded as
  missing). It is not a Guardian hook (it would recurse); the Guardian's own
  chain is the ACS audit record."""

from dataclasses import dataclass

from guardian.shared.acs_client.errors import GuardDenied

FAIL_CLOSED = "fail_closed"
DEGRADE_SAFE = "degrade_safe"


@dataclass(frozen=True)
class Operation:
    name: str
    op_class: str
    method: str
    posture: str = FAIL_CLOSED


_ROWS = (
    ("session.start", "identity_authorization", "steps/sessionStart"),
    ("agbom.snapshot", "component_change", "agbom/snapshot"),
    ("turn.start", "identity_authorization", "steps/turnStart"),
    ("user.message", "identity_authorization", "steps/userMessage"),
    ("memory.read", "protected_read", "steps/toolCallRequest"),
    ("memory.ingest", "protected_read", "steps/memoryContextRetrieval"),
    ("corpus.search", "protected_read", "steps/toolCallRequest"),
    ("knowledge.ingest", "protected_read", "steps/knowledgeRetrieval"),
    ("model.generate", "side_effect", "steps/toolCallRequest"),
    ("agbom.change", "component_change", "agbom/changed"),
    ("model.result", "side_effect", "steps/toolCallResult"),
    ("session.replay.read", "protected_read", "steps/toolCallRequest"),
    ("session.replay.result", "protected_read", "steps/toolCallResult"),
    ("response.deliver", "response_delivery", "steps/agentResponse"),
    ("trajectory.append", "state_write", "steps/memoryStore"),
    ("records.append", "state_write", "steps/memoryStore"),
    ("memory.write", "state_write", "steps/memoryStore"),
    ("turn.end", "identity_authorization", "steps/turnEnd"),
    ("session.end", "identity_authorization", "steps/sessionEnd"),
)
OPERATIONS = {name: Operation(name, op_class, method) for name, op_class, method in _ROWS}
OPERATIONS["audit.emit"] = Operation("audit.emit", "audit_trace_emission", "", DEGRADE_SAFE)


def classify(name: str) -> Operation:
    """The operation's registered class and gating method, or GuardDenied:
    an operation that isn't classified doesn't run (X-03). The audit
    emission is not a Guardian step, so it can't be gated through here."""
    operation = OPERATIONS.get(name)
    if operation is None or operation.posture != FAIL_CLOSED:
        raise GuardDenied("unclassified_operation")
    return operation
