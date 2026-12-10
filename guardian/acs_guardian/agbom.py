# component: acs_guardian
# role: acs_guardian_agbom_inventory_and_serialisation
# consumes: specification/acs/v0.1.0/inspect/format-mapping.json (rules, as prose)
# produces: AgbomFault, apply_change, component, to_cyclonedx
# db_role: none

"""The session's canonical AgBOM (ACS-Inspect, F16-T13; Inspect-Dynamic, T14).

`apply_change` turns an agbom/changed payload into the session's next
canonical document: a full_snapshot replaces it; a diff's `added` ids must be
new, `removed` and `changed` ids must exist with the stated type, and a
`changed` entry's `before` must equal the component as the Guardian has it
(so a client can't rewrite history it didn't report). AgbomFault otherwise.

`to_cyclonedx` is the Guardian's serialisation on request (conformance.md
ACS-Inspect 2: at least one of CycloneDX 1.6, SPDX 3.0, SWID), derived
deterministically from the canonical document by the pinned mapping
(inspect/format-mapping.json; inspect/extend_cyclonedx.md): one component per
canonical component with `bom-ref` = id; model -> `machine-learning-model`
(format-mapping.json's name; extend_cyclonedx.md says `ai-model`, and the
JSON mapping is used); tool -> `application`; knowledge_source and
mcp_server -> `service`; memory_store -> `data`; registration provenance in
`properties` as `acs:provenance:origin` and `acs:provenance:source_id`; the
generator in `metadata.tools`. HERA's AgBOM has no agent_capability or skill
components, so no `compositions` are emitted."""

import copy
from typing import Optional

_CDX_TYPES = {
    "model": "machine-learning-model", "tool": "application", "knowledge_source": "service",
    "mcp_server": "service", "a2a_peer": "service", "memory_store": "data",
    "agent_capability": "application", "skill": "application",
}


class AgbomFault(Exception):
    """The change doesn't apply to the session's AgBOM."""


def component(document: Optional[dict], component_id: str) -> Optional[dict]:
    for item in (document or {}).get("components", ()):
        if item["id"] == component_id:
            return item
    return None


def apply_change(document: dict, payload: dict) -> dict:
    if "full_snapshot" in payload:
        return copy.deepcopy(payload["full_snapshot"])
    diff = payload["diff"]
    result = copy.deepcopy(document)
    components = {item["id"]: item for item in result["components"]}
    for item in diff.get("removed", ()):
        found = components.get(item["id"])
        if found is None or found["type"] != item["type"]:
            raise AgbomFault("removed component unknown")
        del components[item["id"]]
    for item in diff.get("changed", ()):
        found = components.get(item["id"])
        if found is None or found["type"] != item["type"] or found != item["before"]:
            raise AgbomFault("changed component's before doesn't match")
        if item["after"]["id"] != item["id"] or item["after"]["type"] != item["type"]:
            raise AgbomFault("a change may not alter a component's id or type")
        components[item["id"]] = copy.deepcopy(item["after"])
    for item in diff.get("added", ()):
        if item["id"] in components:
            raise AgbomFault("added component already present")
        components[item["id"]] = copy.deepcopy(item)
    result["components"] = list(components.values())
    return result


def _properties(item: dict) -> list:
    properties = []
    for name in ("model_fields", "tool_fields", "knowledge_source_fields",
                 "memory_store_fields"):
        for key, value in sorted((item.get(name) or {}).items()):
            if type(value) in (str, int, float, bool):
                properties.append({"name": f"acs:{key}", "value": str(value)})
    if "endpoint" in item:
        properties.append({"name": "acs:endpoint", "value": item["endpoint"]})
    provenance = item.get("registration_provenance") or {}
    if provenance:
        properties.append({"name": "acs:provenance:origin", "value": provenance["origin"]})
        if "source_id" in provenance:
            properties.append({"name": "acs:provenance:source_id",
                               "value": provenance["source_id"]})
    return properties


def to_cyclonedx(document: dict, *, generator_version: str) -> dict:
    components = []
    for item in document["components"]:
        entry = {"type": _CDX_TYPES[item["type"]], "bom-ref": item["id"],
                 "name": item.get("name", item["id"])}
        if "version" in item:
            entry["version"] = item["version"]
        if "provider" in item:
            entry["supplier"] = {"name": item["provider"]}
        properties = _properties(item)
        if properties:
            entry["properties"] = properties
        components.append(entry)
    metadata = {"tools": [{"name": "guardian-demo", "version": generator_version}],
                "component": {"type": "application", "bom-ref": document["agent"]["agent_id"],
                              "name": document["agent"].get("name",
                                                            document["agent"]["agent_id"])}}
    if "generated_at" in document:
        metadata["timestamp"] = document["generated_at"]
    return {"bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
            "metadata": metadata, "components": components}
