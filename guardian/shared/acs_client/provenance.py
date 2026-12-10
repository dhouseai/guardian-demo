# component: shared_acs_client
# role: acs_client_deterministic_provenance
# consumes: none
# produces: ProvenanceFactory
# db_role: none

"""Field-level provenance from HERA's own code (ACS-Provenance, F16-T15;
pinned §7: "populated by deterministic code outside the LLM's output path";
the P12 principle that model text can't author provenance).

The client declares `provenance_producer: deterministic` and attaches a
Provenance object to every data-bearing field it emits (all-or-nothing per
session: payload builders use one factory, and the strict schemas refuse a
missing one before a request leaves). Ids are `pv-<n>`, unique within the
ACS session. The facts come from where the data crossed into the turn:

| data | origin | source_id | derived_from |
| --- | --- | --- | --- |
| the user's query | user_input | `hera:query` | - |
| the Intent's parser | user_input | `hera:jwt-capability-scope` | - |
| a corpus result | retrieved | `hera:corpus:<result title>` | - |
| the evidence text given to the model | retrieved | `hera:evidence` | the results |
| the user's memory context | retrieved | `hera:memory:user` | - |
| the worker's answer | agent_generated | `model:<served weights sha256>` | query, evidence |
| a replayed persisted step | tool_output | `hera:trajectory` | - |
| a resource or cursor argument | system / user_input | `hera:resource` / `hera:cursor` | - |
| a persisted record | agent_generated | `hera:<store>` | what it holds |
| an AgBOM component | system | `hera:config:<component>` | - |

The model's served identity comes from the model host's execution
provenance (code-stamped, P12), never from the answer text."""

import itertools


class ProvenanceFactory:
    def __init__(self):
        self._ids = itertools.count(1)

    def new(self, origin: str, source_id: str, derived_from=()) -> dict:
        item = {"provenance_id": f"pv-{next(self._ids)}", "origin": origin,
                "source_id": source_id}
        lineage = [parent["provenance_id"] for parent in derived_from]
        if lineage:
            item["derived_from"] = lineage
        return item
