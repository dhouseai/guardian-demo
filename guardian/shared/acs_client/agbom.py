# component: shared_acs_client
# role: acs_client_agbom_inventory
# consumes: guardian/shared/model_host/client.py, guardian/shared/llm_endpoints.py,
#           guardian/shared/acs_client/provenance.py
# produces: WORKER_COMPONENT, build_agbom, worker_component, resolve_worker,
#           served_worker_component, changed_payload, added_payload
# db_role: none

"""The turn's AgBOM (ACS-Inspect, F16-T13; Inspect-Dynamic, T14), from the
runtime itself, not a list someone maintains:

- tools: `text_search` (capability `datastore.read`) and, when the turn has a
  worker hop, `summarize` (`model.generate`);
- the knowledge source: the shared corpus (`search_index`);
- memory stores: the session trajectory (`atdp_trajectory`, session scope),
  the data-proxy records (`data_proxy_records`, user scope) and, for an
  authenticated caller, user memory (`user_memory`, user scope);
- the worker model, only for a worker turn: what the model host resolves
  the `worker` role to now (`GET /roles/worker`, Phase 3 S8), identified by
  its weights SHA-256 (`version`; Q3/D-10), with its key as `name`, the host
  as `endpoint` and its context length. Resolution failing refuses the turn
  as the worker hop itself would (503/502), never a guessed model. The guard
  resolves it only when the turn calls the worker, and adds it and the
  `summarize` tool with `added_payload` (review finding 4).

Every component carries `registration_provenance` (origin `system`, source
`hera:config:<component>`), as ACS-Provenance requires.

**Mid-session change (Inspect-Dynamic).** The snapshot is taken at the
turn's start; the model that actually answers is known only from the host's
execution provenance (code-stamped, P12) on the answer. If its weights
digest differs from the snapshot's (the host's binding moved between the
two, or another model served), the client sends `agbom/changed` with the
before and after component before the result enters the turn, and the
Guardian decides (DENY blocks the turn before anything is logged). Tools,
the corpus and the stores are fixed by code within a turn (one ACS session
per turn, AD-5), so the model is the mutation class this deployment has."""

import os
from typing import Optional

from guardian.shared.llm_endpoints import MODEL_HOST_TOKEN_ENV, MODEL_HOST_URL_ENV

WORKER_COMPONENT = "urn:hera:model:worker"
AGBOM_VERSION = "0.1.0"


def _registered(item: dict, factory) -> dict:
    item["registration_provenance"] = factory.new("system", f"hera:config:{item['name']}")
    return item


def worker_component(*, key: str, digest: str, context_window: int, endpoint: str,
                     factory) -> dict:
    return _registered({"id": WORKER_COMPONENT, "type": "model", "name": key,
                        "version": digest, "provider": "hera-model-host",
                        "endpoint": endpoint, "model_fields": {"context_window": context_window}},
                       factory)


def resolve_worker(factory) -> dict:
    """The worker model the host resolves now, as an AgBOM component."""
    # Imported here, not at the top: the model host's client reaches the hardware
    # scheduler and redis, which the browser mode (Pyodide) hasn't got, and only
    # resolving a worker needs it (D-3d, R-55).
    from guardian.shared.model_host.client import role_model
    from guardian.shared.model_host.role_bindings import ROLE_WORKER

    url = os.environ.get(MODEL_HOST_URL_ENV, "").strip()
    hosted = role_model(url, ROLE_WORKER, os.environ.get(MODEL_HOST_TOKEN_ENV))
    return worker_component(key=hosted.model_key, digest=hosted.weights_sha256,
                            context_window=hosted.context_length, endpoint=url.rstrip("/"),
                            factory=factory)


def build_agbom(*, agent_id: str, authenticated: bool, worker: Optional[dict], factory,
                generated_at: str) -> dict:
    components = [
        _registered({"id": "urn:hera:tool:text_search", "type": "tool", "name": "text_search",
                     "version": "1", "provider": "hera",
                     "tool_fields": {"capability": "datastore.read"}}, factory),
        _registered({"id": "urn:hera:knowledge:corpus", "type": "knowledge_source",
                     "name": "hera-shared-corpus",
                     "knowledge_source_fields": {"source_type": "search_index"}}, factory),
        _registered({"id": "urn:hera:memory:atdp_trajectory", "type": "memory_store",
                     "name": "atdp_trajectory",
                     "memory_store_fields": {"scope": "session", "store_type": "jsonl"}}, factory),
        _registered({"id": "urn:hera:memory:data_proxy_records", "type": "memory_store",
                     "name": "data_proxy_records",
                     "memory_store_fields": {"scope": "user", "store_type": "jsonl"}}, factory),
    ]
    if authenticated:
        components.append(_registered({"id": "urn:hera:memory:user_memory",
                                       "type": "memory_store", "name": "user_memory",
                                       "memory_store_fields": {"scope": "user",
                                                               "store_type": "pyramid"}},
                                      factory))
    if worker is not None:
        components.extend((_summarize_tool(factory), worker))
    return {"agbom_version": AGBOM_VERSION,
            "agent": {"agent_id": agent_id, "name": "query runtime"},
            "components": components, "generated_at": generated_at}


def _summarize_tool(factory) -> dict:
    return _registered({"id": "urn:hera:tool:summarize", "type": "tool", "name": "summarize",
                        "version": "1", "provider": "hera",
                        "tool_fields": {"capability": "model.generate"}}, factory)


def added_payload(worker: dict, factory) -> dict:
    """agbom/changed adding the worker hop's components to a session's AgBOM."""
    return {"diff": {"added": [_summarize_tool(factory), worker]}, "reason": "component_added"}


def served_worker_component(snapshot_worker: dict, provenance, factory) -> Optional[dict]:
    """The component the answer's execution provenance names, if it differs
    from the snapshot's worker; None when they match."""
    digest = provenance.served_identity.weights_sha256
    if digest == snapshot_worker["version"] and provenance.served_key == snapshot_worker["name"]:
        return None
    return worker_component(key=provenance.served_key, digest=digest,
                            context_window=snapshot_worker["model_fields"]["context_window"],
                            endpoint=snapshot_worker["endpoint"], factory=factory)


def changed_payload(before: dict, after: dict, trigger_step_id: str) -> dict:
    return {"diff": {"changed": [{"id": before["id"], "type": "model", "before": before,
                                  "after": after}]},
            "reason": "component_upgraded", "trigger_step_id": trigger_step_id}
