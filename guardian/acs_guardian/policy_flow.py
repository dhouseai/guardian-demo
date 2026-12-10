# component: acs_guardian
# role: acs_guardian_provenance_information_flow_rules
# consumes: guardian/acs_guardian/verdict.py, guardian/acs_guardian/bundle.py,
#           guardian/acs_guardian/context.py
# produces: check_provenance, check_flow
# db_role: none

"""Provenance-driven information-flow enforcement (F16-T05 with ACS-Provenance,
T15; pinned §7; AD-7: composed with IBAC, never replacing it).

**Consistency** (`check_provenance`, before any other rule reads lineage):
a provenance_id reused with other facts is forged or inconsistent; a
derived_from naming an id this session hasn't seen is dangling. Both DENY.

**Channel origins** (`check_flow`): provenance is filled by HERA's code at
its source boundary (§7, never by the model), so the origin must fit the
channel the data arrived on, else the label is forged:
- userMessage content: `user_input`;
- knowledgeRetrieval and memoryContextRetrieval results: `retrieved`;
- toolCallResult outputs: `tool_output`, or `agent_generated` with lineage;
- agentResponse content: what the agent delivers, never labelled as user or
  system input. Model output is `agent_generated` with lineage; retrieved or
  tool data delivered as such must cite a provenance id the session already
  admitted through its gated channel (knowledgeRetrieval, toolCallResult):
  the agent can't deliver "retrieved" data that never came through a gate.
Any `agent_generated` item, on any hook, needs a non-empty derived_from.

**Trust** (§7.2, derived in policy, not on the wire):
- a tool's control arguments (the bundle's control_arguments: what to search for,
  which resource, what to ask the model) must have trusted lineage. An
  untrusted value steering a tool is a FIDES-style P-T violation: DENY
  (`untrusted_into_consequential`). Data arguments (the evidence a model
  summarises) may be untrusted; that is what they're for;
- a retrieval's query must be trusted for the same reason;
- a write to a trusted-only store (the bundle's trusted_only_stores: user memory,
  which later turns read back as context) with untrusted lineage would need
  an approver's ASK; it is recoverable (the user can state the fact
  themselves), so with no approver the engine substitutes DEFER with
  `timeout_decision: deny` (§9.2 #1)."""

from typing import Optional

from guardian.acs_guardian.context import ProvenanceFault
from guardian.acs_guardian.verdict import Step, Verdict, ask, deny

_ORIGINS = {
    "steps/userMessage": frozenset({"user_input"}),
    "steps/knowledgeRetrieval": frozenset({"retrieved"}),
    "steps/memoryContextRetrieval": frozenset({"retrieved"}),
    "steps/toolCallResult": frozenset({"tool_output", "agent_generated"}),
    "steps/agentResponse": frozenset({"agent_generated", "retrieved", "tool_output"}),
}
_DERIVED = frozenset({"agent_generated"})


def _channel_items(step: Step) -> list:
    payload = step.payload
    if step.method in ("steps/userMessage", "steps/agentResponse"):
        return [item["provenance"] for item in payload["content"]]
    if step.method in ("steps/knowledgeRetrieval", "steps/memoryContextRetrieval"):
        return [item["provenance"] for item in payload["results"]]
    if step.method == "steps/toolCallResult":
        return [item["provenance"] for item in payload["outputs"]]
    return []


def check_provenance(step: Step, fault: Optional[ProvenanceFault]) -> Optional[Verdict]:
    if fault is None:
        return None
    reasoning = ("a provenance id was reused with other facts" if fault.code ==
                 "provenance_inconsistent" else "lineage names data this session never saw")
    return deny("flow", fault.code.replace("_", "-"), reasoning, fault.code,
                cited=(fault.provenance_id,))


def _forged(step: Step) -> Optional[Verdict]:
    allowed = _ORIGINS.get(step.method)
    if allowed is None:
        return None
    for item in _channel_items(step):
        pid = item["provenance_id"]
        bad = item["origin"] not in allowed or (
            item["origin"] in _DERIVED and not item.get("derived_from"))
        if step.method == "steps/agentResponse" and item["origin"] not in _DERIVED:
            bad = bad or pid in step.pending  # delivered data must have entered through a gate
        if bad:
            return deny("flow", "channel-origin", "provenance doesn't fit the channel the data "
                        "arrived on", "provenance_forged", cited=(pid,))
    return None


def _trusted(step: Step, item: dict) -> bool:
    return step.ctx.graph.trusted(item["provenance_id"], step.pending)


def check_flow(step: Step) -> Optional[Verdict]:
    found = _forged(step)
    if found is not None:
        return found
    payload = step.payload
    if step.method == "steps/toolCallRequest":
        control = step.bundle.control_arguments.get(payload["tool"]["name"],
                                                    frozenset(payload["arguments"]))
        for name, argument in payload["arguments"].items():
            if name in control and not _trusted(step, argument["provenance"]):
                return deny("flow", "control-argument-trust", f"untrusted data steers the "
                            f"tool's {name!r} argument", "untrusted_into_consequential",
                            cited=(argument["provenance"]["provenance_id"],))
    elif step.method == "steps/knowledgeRetrieval":
        if not _trusted(step, payload["query"]["provenance"]):
            return deny("flow", "query-trust", "an untrusted query drove retrieval",
                        "untrusted_into_consequential",
                        cited=(payload["query"]["provenance"]["provenance_id"],))
    elif step.method == "steps/memoryStore":
        store = (payload.get("memory_store") or {}).get("name")
        provenance = payload["content"]["provenance"]
        if store in step.bundle.trusted_only_stores and not _trusted(step, provenance):
            return ask("flow", "trusted-store-integrity", "untrusted data would enter a store "
                       "later read back as trusted context", "untrusted_into_consequential",
                       recoverable=True, cited=(provenance["provenance_id"],))
    return None
