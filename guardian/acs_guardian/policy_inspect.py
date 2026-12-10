# component: acs_guardian
# role: acs_guardian_inventory_rules
# consumes: guardian/acs_guardian/agbom.py, guardian/acs_guardian/bundle.py,
#           guardian/acs_guardian/verdict.py
# produces: next_agbom, check_inventory, check_model_steps
# db_role: none

"""Inventory-dependent policy (ACS-Inspect, F16-T13; Inspect-Dynamic, T14).

HERA's policy depends on the active model's identity (verified runs and the
S2L marker key on weights_sha256, P4-S4 and P4-S6), so Inspect is required
(conformance.md: "Required when Guardian policy depends on component
inventory"). Rules on a snapshot, and on the document a change would produce:
- `agent.agent_id` is the requests' metadata.agent_id;
- every component carries `registration_provenance` (inspect/README.md: MUST
  under ACS-Provenance);
- a model component's `version` is its 64-hex weights SHA-256, HERA's model
  identity (Q3/D-10), so policy compares digests, never file names;
- no banned model digest or tool; with an allowlist, every model on it.

Inspect-Dynamic: a model step must match the session's current inventory.
A toolCallRequest for a model tool (the bundle's model_tools) needs that model's
component; its toolCallResult's outputs must each name the model they came
from as `source_id` `model:<digest>` equal to that component's version. A
model that served the turn without an agbom/changed first is a silent swap:
DENY `agbom_mismatch`."""

import re
from typing import Optional

from guardian.acs_guardian.agbom import AgbomFault, apply_change, component
from guardian.acs_guardian.verdict import Step, Verdict, deny

_DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)


def next_agbom(step: Step) -> tuple[Optional[dict], Optional[Verdict]]:
    """The document this snapshot or change would make current, or a DENY."""
    if step.method == "agbom/snapshot":
        return step.payload["agbom"], None
    try:
        return apply_change(step.ctx.agbom, step.payload), None
    except AgbomFault as fault:
        return None, deny("inspect", "agbom-change", str(fault), "agbom_change_invalid")


def check_inventory(step: Step, document: dict) -> Optional[Verdict]:
    bundle = step.bundle
    if document["agent"]["agent_id"] != step.metadata["agent_id"]:
        return deny("inspect", "agbom-agent", "the AgBOM describes another agent",
                    "agbom_agent_mismatch")
    for item in document["components"]:
        if "registration_provenance" not in item:
            return deny("inspect", "agbom-provenance", "a component has no registration "
                        "provenance", "provenance_missing")
        if item["type"] == "tool" and item.get("name") in bundle.banned_tools:
            return deny("inspect", "banned-tool", "the inventory holds a banned tool",
                        "banned_component")
        if item["type"] != "model":
            continue
        version = item.get("version")
        if type(version) is not str or not _DIGEST.fullmatch(version):
            return deny("inspect", "model-identity", "a model isn't identified by its weights "
                        "digest", "agbom_model_identity")
        if version in bundle.banned_model_digests:
            return deny("inspect", "banned-model", "the inventory holds a banned model",
                        "banned_component")
        allowed = bundle.allowed_model_digests
        if allowed is not None and version not in allowed:
            return deny("inspect", "model-allowlist", "the model is not on the allowlist",
                        "model_not_allowed")
    return None


def check_model_steps(step: Step) -> Optional[Verdict]:
    if step.method not in ("steps/toolCallRequest", "steps/toolCallResult"):
        return None
    component_id = step.bundle.model_tools.get(step.payload["tool"]["name"])
    if component_id is None:
        return None
    model = component(step.ctx.agbom, component_id)
    if model is None:
        return deny("inspect", "model-in-inventory", "the model tool has no model in the "
                    "session's AgBOM", "agbom_component_missing")
    if step.method == "steps/toolCallResult":
        expected = f"model:{model['version']}"
        for output in step.payload["outputs"]:
            if output["provenance"].get("source_id") != expected:
                return deny("inspect", "model-swap", "the answer came from a model the session's"
                            " AgBOM doesn't hold", "agbom_mismatch",
                            cited=(output["provenance"]["provenance_id"],))
    return None
