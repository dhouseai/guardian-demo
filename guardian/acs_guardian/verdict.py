# component: acs_guardian
# role: acs_guardian_policy_verdict_types
# consumes: guardian/acs_guardian/context.py, guardian/acs_guardian/bundle.py,
#           guardian/shared/acs/builders.py
# produces: Verdict, Step, deny, ask, modify, decision_response
# db_role: none

"""What a policy rule sees (`Step`) and returns (`Verdict`, or None for
allow). Rules are deterministic functions of the step and the session's
state (§12.1: input = request envelope + SessionContext + Intent +
provenance; output = a decision). The engine composes them (§6.2): the first
non-allow verdict decides, and a MODIFY applies only if every other rule
allows. `decision_response` is the engine's unsigned answer for a verdict
(moved out of engine.py for its 300-line limit, R2-4/R2-5); it names the
bundle's policy."""

import time
from dataclasses import dataclass
from typing import Optional

from guardian.acs_guardian.bundle import BundleConfig
from guardian.acs_guardian.context import SessionContext
from guardian.shared.acs.builders import build_response


@dataclass(frozen=True)
class Step:
    method: str
    request_id: str
    params: dict
    payload: dict
    ctx: SessionContext
    bundle: BundleConfig
    provenance: tuple  # the payload's Provenance objects, document order
    pending: dict  # ProvenanceGraph.check's new nodes for this payload

    @property
    def metadata(self) -> dict:
        return self.params["metadata"]

    @property
    def turn_id(self) -> Optional[str]:
        return self.metadata.get("turn_id")


@dataclass(frozen=True)
class Verdict:
    decision: str  # deny, modify or ask (substituted by the engine, §9.2)
    paradigm: str
    rule_id: str
    reasoning: str
    reason_codes: tuple = ()
    cited: tuple = ()
    modifications: Optional[dict] = None
    recoverable: bool = False


def deny(paradigm: str, rule_id: str, reasoning: str, *codes: str, cited=()) -> Verdict:
    return Verdict("deny", paradigm, rule_id, reasoning, tuple(codes), tuple(cited))


def ask(paradigm: str, rule_id: str, reasoning: str, *codes: str, recoverable: bool,
        cited=()) -> Verdict:
    return Verdict("ask", paradigm, rule_id, reasoning, tuple(codes), tuple(cited),
                   recoverable=recoverable)


def modify(paradigm: str, rule_id: str, reasoning: str, modifications: dict,
           *codes: str) -> Verdict:
    return Verdict("modify", paradigm, rule_id, reasoning, tuple(codes),
                   modifications=modifications)


def decision_response(request: dict, verdict: Verdict | None, head: str, started: float,
                      bundle: BundleConfig) -> dict:
    reference = {"policy_id": bundle.policy_id, "policy_version": bundle.policy_version,
                 "policy_name": verdict.paradigm if verdict else "baseline",
                 "rule_id": verdict.rule_id if verdict else "allow"}
    extra = {"chain_hash": head, "policy_references": [reference],
             "metadata": {"evaluator": "deterministic",
                          "evaluator_version": f"{bundle.policy_id}/"
                                               f"{bundle.policy_version}",
                          "evaluation_duration_ms": int((time.monotonic() - started) * 1000)}}
    if verdict is not None:
        if verdict.reason_codes:
            extra["reason_codes"] = list(dict.fromkeys(verdict.reason_codes))
        if verdict.cited:
            extra["cited_provenance_ids"] = list(dict.fromkeys(verdict.cited))
        if verdict.decision == "modify":
            extra["modifications"] = verdict.modifications
        if verdict.decision == "defer":
            extra["defer_details"] = {
                "reason": "pending_dependency", "resolution_method": "human_approval",
                "resolution_timeout_ms": bundle.defer_resolution_timeout_ms,
                "timeout_decision": "deny"}
    return build_response(envelope_id=request["id"],
                          request_id=request["params"]["request_id"],
                          decision=verdict.decision if verdict else "allow",
                          reasoning=verdict.reasoning if verdict else "allowed", extra=extra)
