# component: shared_acs_client
# role: acs_client_hook_payload_builders
# consumes: guardian/shared/acs/resources.py, guardian/shared/acs_client/provenance.py
# produces: session_start, turn_start, turn_end, session_end, user_message, tool_request,
#           tool_result, knowledge_retrieval, memory_context, agent_response, memory_store,
#           intent_capabilities, user_context
# db_role: none

"""HERA's hook payloads (F16-T09 to T11; C-13), shaped by the pinned base
schemas and the strict ACS-Provenance variants (every data-bearing value has
a Provenance object). The guard facade builds them; the channel validates
each against its strict schema before it is sent.

The design-principle-2 rule ("the agent MUST NOT have knowledge of hooks",
§1) holds by construction: these payloads go to the Guardian only. The
worker's prompt is built by `ask_worker` from the query and evidence and
never contains a hook, envelope, decision or provenance object."""

from typing import Optional

from guardian.shared.acs import resources

TOOL_VERSION = "1"


def user_context(user_id: str, authenticated: bool) -> dict:
    return {"user_id": user_id, "authentication_method": "jwt" if authenticated else "none"}


def intent_capabilities(*, tenant_id: str, user_id: str, hera_session_id: str,
                        authenticated: bool, permitted_tools, worker: bool,
                        replay: bool) -> list:
    """Intent.parsed, from the server-resolved capability scope (never the
    model): the tools the identity may use and its own stores."""
    caps = []
    if replay:
        caps.append(("atdp_trajectory", "read",
                     resources.session_resource(tenant_id, hera_session_id, "trajectory")))
    else:
        if "text_search" in permitted_tools:
            caps.append(("text_search", "read", resources.CORPUS))
        if worker:
            caps.append(("summarize", "generate", resources.WORKER_ROLE))
        if authenticated:
            memory = resources.user_resource(tenant_id, user_id, "memory")
            caps += [("user_memory", "read", memory), ("user_memory", "update", memory),
                     ("atdp_trajectory", "create",
                      resources.session_resource(tenant_id, hera_session_id, "trajectory")),
                     ("data_proxy_records", "create",
                      resources.user_resource(tenant_id, user_id, "records"))]
        else:
            caps += [("atdp_trajectory", "create",
                      resources.anonymous_session_resource(hera_session_id, "trajectory")),
                     ("data_proxy_records", "create", resources.ANONYMOUS_RECORDS)]
    return [{"tool": tool, "operation": op, "resource": res} for tool, op, res in caps]


def session_start(*, user_id: str, tenant_id: str, hera_session_id: str, authenticated: bool,
                  capabilities: list, parser_provenance: dict) -> dict:
    return {"user_identity": user_context(user_id, authenticated), "policy_mode": "strict",
            "intent": {"raw": "server-resolved capability scope", "parsed": capabilities,
                       "parser_provenance": parser_provenance, "scope_mode": "strict"},
            "platform_context": {"hera_tenant_id": tenant_id,
                                 "hera_session_id": hera_session_id,
                                 "authenticated": authenticated}}


def turn_start(turn_id: str, triggered_by: str = "user_message") -> dict:
    return {"turn_id": turn_id, "triggered_by": triggered_by}


def turn_end(turn_id: str, outcome: str, step_count: int) -> dict:
    return {"turn_id": turn_id, "outcome": outcome, "step_count": step_count}


def session_end(reason: str, final_chain_hash: Optional[str], step_count: int) -> dict:
    payload = {"reason": reason, "summary": {"outcome": reason, "step_count": step_count}}
    if final_chain_hash is not None:
        payload["final_chain_hash"] = final_chain_hash
    return payload


def user_message(query: str, provenance: dict) -> dict:
    return {"content": [{"type": "text", "value": query, "provenance": provenance}]}


def tool_request(tool: str, operation: str, capability: str, arguments: dict) -> dict:
    """`arguments`: name -> (value, provenance)."""
    return {"tool": {"name": tool, "version": TOOL_VERSION, "provider": "hera"},
            "operation": operation, "capability": capability,
            "arguments": {name: {"value": value, "provenance": provenance}
                          for name, (value, provenance) in arguments.items()}}


def tool_result(tool: str, request_id: str, status: str, outputs: list,
                duration_ms: int) -> dict:
    """`outputs`: (value, provenance) pairs."""
    return {"tool": {"name": tool, "version": TOOL_VERSION, "provider": "hera"},
            "request_id_ref": request_id, "exit_status": status, "duration_ms": duration_ms,
            "outputs": [{"value": value, "provenance": provenance}
                        for value, provenance in outputs]}


def knowledge_retrieval(query: str, query_provenance: dict, results: list,
                        provenances: list) -> dict:
    return {"query": {"value": query, "provenance": query_provenance},
            "source": {"name": "hera-shared-corpus", "type": "search_index"},
            "results": [{"value": result, "source_id": provenance["source_id"],
                         "provenance": provenance}
                        for result, provenance in zip(results, provenances, strict=True)]}


def memory_context(value: str, provenance: dict) -> dict:
    return {"memory_store": {"name": "user_memory", "scope": "user"},
            "results": [{"memory_id": "profile-and-topics", "value": value,
                         "provenance": provenance}]}


def agent_response(items: list) -> dict:
    """`items`: (value, provenance) pairs, in delivery order."""
    return {"content": [{"type": "text", "value": value, "provenance": provenance}
                        for value, provenance in items]}


def memory_store(store: str, scope: str, operation: str, resource: str, value,
                 provenance: dict, effect: str) -> dict:
    return {"memory_store": {"name": store, "scope": scope}, "operation": operation,
            "content": {"value": value, "provenance": provenance},
            "metadata": {"resource": resource, "effect": effect}}
