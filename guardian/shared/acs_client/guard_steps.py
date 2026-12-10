# component: shared_acs_client
# role: acs_client_guarded_turn_steps
# consumes: guardian/shared/acs_client (payloads, agbom, errors), guardian/shared/acs/resources.py,
#           guardian/shared/points/step_gate.py
# produces: TurnSteps, Write
# db_role: none

"""The guarded steps of one HERA turn (F16-T09 to T11, T14, T15): each asks
the Guardian before its effect and returns the values the effect may use
(MODIFY applied), or raises (GuardDenied, GuardUnavailable). The hybrid,
effect-based mapping (AD-9 as settled):

| HERA effect | before it | after it, before the data is used |
| --- | --- | --- |
| the user's query enters the turn | userMessage | - |
| read the user's memory | toolCallRequest `user_memory` read | memoryContextRetrieval |
| search the corpus | toolCallRequest `text_search` read | knowledgeRetrieval |
| call the model | agbom/changed (added), toolCallRequest | [agbom/changed], toolCallResult |
| deliver the answer and memory context | agentResponse (before any SSE frame) | - |
| append to the trajectory / records | memoryStore, every write decided first | - |
| update user memory | memoryStore per origin group | - |
| replay a persisted turn | toolCallRequest `atdp_trajectory` read | toolCallResult, agentResponse |

`authorize_writes` decides every persistence write of the turn before the
first one starts, so a denial leaves nothing written and nothing partial.
A MODIFY on a write, or on the model's evidence argument, can't be mapped
back onto HERA's write or prompt: it is refused (`modify_not_applicable`), as
is one that turns a whole result or replayed step into a non-object (R2-6).

The step-gate point (S2-04a): `authorize_writes` takes the core's write
descriptors and names each as today's ACS write (G-14): the resources from
the turn's identity, the lineage from the step it derives from (search: the
results' provenance, or the query's when there are none; worker: the
answer's). A step called once the turn is finished or aborted raises
GuardConfigError("step_after_turn_end") before anything is sent (G-5,
CT-54)."""

import time
from dataclasses import dataclass, replace

from guardian.shared.acs import resources
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.agbom import changed_payload, served_worker_component
from guardian.shared.acs_client.errors import GuardConfigError, GuardDenied
from guardian.shared.points.step_gate import HOP_WRITES, WriteDescriptor, turn_writes
from guardian.shared.query_worker_hop import evidence_text


@dataclass(frozen=True)
class Write:
    operation: str  # trajectory.append or records.append
    store: str
    scope: str
    resource: str
    value: dict
    derived_from: tuple


def _text(value, method: str) -> str:
    if type(value) is not str:
        raise GuardDenied("modify_not_applicable", method=method)
    return value


def _record(value, method: str) -> dict:
    if type(value) is not dict:
        raise GuardDenied("modify_not_applicable", method=method)
    return value


class TurnSteps:
    def _resource(self, uri: str) -> tuple:
        return uri, self._factory.new("system", "hera:resource")

    def _check_open(self, step: str) -> None:
        if self.state != "open":  # G-5: no Guardian request, no effect
            raise GuardConfigError("step_after_turn_end", method=step)

    def user_message(self, query: str) -> str:
        self._check_open("user_message")
        self._query_prov = self._factory.new("user_input", "hera:query")
        decided = self._decide("user.message", payloads.user_message(query, self._query_prov))
        return _text(decided["content"][0]["value"], "steps/userMessage")

    def read_memory(self, read):
        """`read()` -> (engine, context text); runs only once the read is allowed.
        The text is delivered with the turn's step, so `respond` decides it
        too; `memory_context` is then the value to log and deliver."""
        self._check_open("read_memory")
        uri = resources.user_resource(self.tenant_id, self.user_id, "memory")
        self._decide("memory.read", payloads.tool_request(
            "user_memory", "read", "memory.read", {"resource": self._resource(uri)}))
        engine, text = read()
        provenance = self._factory.new("retrieved", "hera:memory:user")
        decided = self._decide("memory.ingest", payloads.memory_context(text, provenance))
        self.memory_context = _text(decided["results"][0]["value"],
                                    "steps/memoryContextRetrieval")
        self._memory_prov = provenance
        return engine, self.memory_context

    def search(self, query: str, run) -> list:
        """`run(query)` -> results; runs only once the search is allowed."""
        self._check_open("search")
        decided = self._decide("corpus.search", payloads.tool_request(
            "text_search", "read", "datastore.read",
            {"query": (query, self._query_prov), "resource": self._resource(resources.CORPUS)}))
        self.query = _text(decided["arguments"]["query"]["value"], "steps/toolCallRequest")
        results = run(self.query)
        self._result_provs = [self._factory.new("retrieved", f"hera:corpus:{r.get('title', '')}")
                              for r in results]
        decided = self._decide("knowledge.ingest", payloads.knowledge_retrieval(
            self.query, self._query_prov, results, self._result_provs))
        return [_record(item["value"], "steps/knowledgeRetrieval") for item in decided["results"]]

    def worker(self, query: str, results: list, run):
        """`run(query)` -> WorkerAnswer, asked about results (the evidence is
        what ask_worker sends the model); runs only once the call is allowed.
        `worker_query` is the query the model was asked (MODIFY applied)."""
        self._check_open("worker")
        self._add_worker()
        evidence = evidence_text(results)
        evidence_prov = self._factory.new("retrieved", "hera:evidence", self._result_provs)
        decided = self._decide("model.generate", payloads.tool_request(
            "summarize", "generate", "model.generate",
            {"query": (query, self._query_prov), "evidence": (evidence, evidence_prov),
             "resource": self._resource(resources.WORKER_ROLE)}))
        if decided["arguments"]["evidence"]["value"] != evidence:
            raise GuardDenied("modify_not_applicable", method="steps/toolCallRequest")
        request_id, started = self._last_request_id, time.monotonic()
        self.worker_query = _text(decided["arguments"]["query"]["value"],
                                  "steps/toolCallRequest")
        answer = run(self.worker_query)
        provenance = answer.response.provenance
        if provenance is None:  # no host record: the answer can't be attributed
            raise GuardDenied("model_identity_unknown", method="steps/toolCallResult")
        changed = served_worker_component(self._worker, provenance, self._factory)
        if changed is not None:
            self._decide("agbom.change", changed_payload(self._worker, changed, request_id),
                         modifiable=False)
            self._worker = changed
        self._answer_prov = self._factory.new(
            "agent_generated", f"model:{provenance.served_identity.weights_sha256}",
            (self._query_prov, evidence_prov))
        decided = self._decide("model.result", payloads.tool_result(
            "summarize", request_id, "success", [(answer.response.content, self._answer_prov)],
            int((time.monotonic() - started) * 1000)))
        text = _text(decided["outputs"][0]["value"], "steps/toolCallResult")
        return answer if text == answer.response.content else replace(
            answer, response=replace(answer.response, content=text))

    def respond(self, results: list, answer):
        """agentResponse before any SSE frame: (results, answer) to deliver.
        The memory context read this turn is delivered too (in the step's
        metadata), so it is decided here and `memory_context` updated, as a
        replay's whole persisted step is (review §I.20.13 R2-1)."""
        self._check_open("respond")
        items = list(zip(results, self._result_provs, strict=True))
        if answer is not None:
            items.append((answer.response.content, self._answer_prov))
        if self._memory_prov is not None:
            items.append((self.memory_context, self._memory_prov))
        if not items:
            items = [("", self._factory.new("agent_generated", "hera:empty-result",
                                            (self._query_prov,)))]
        decided = self._decide("response.deliver", payloads.agent_response(items))
        values = [item["value"] for item in decided["content"]]
        delivered = [_record(value, "steps/agentResponse") for value in values[:len(results)]]
        if self._memory_prov is not None:
            self.memory_context = _text(values[-1], "steps/agentResponse")
        if answer is not None:
            text = _text(values[len(results)], "steps/agentResponse")
            if text != answer.response.content:
                answer = replace(answer, response=replace(answer.response, content=text))
        return delivered, answer

    def authorize_writes(self, writes) -> None:
        """Decide every persistence write before any happens (no partial write).
        Each is a core WriteDescriptor, named here (G-14), or today's Write,
        which query_pipeline passes until S2-11 routes it through the point."""
        self._check_open("authorize_writes")
        writes = [self._named(w) if isinstance(w, WriteDescriptor) else w for w in writes]
        for write in writes:
            provenance = self._factory.new("agent_generated", f"hera:{write.store}",
                                           write.derived_from or (self._query_prov,))
            payload = payloads.memory_store(write.store, write.scope, "create", write.resource,
                                            write.value, provenance, write.operation)
            self._decide(write.operation, payload, modifiable=False)

    def memory_records(self, by_user: list, by_agent: list) -> list:
        """The user-memory records the Guardian allows writing. Each origin
        group is its own memoryStore: records from the user's words derive
        from the query (trusted); records from the agent's message derive
        from the retrieved results (untrusted: the Guardian defers, and the
        expired DEFER drops them). Nothing is written here."""
        self._check_open("memory_records")
        allowed = []
        uri = resources.user_resource(self.tenant_id, self.user_id, "memory")
        groups = ((by_user, (self._query_prov,)),
                  (by_agent, tuple(self._result_provs) or (self._query_prov,)))
        for records, lineage in groups:
            if not records:
                continue
            provenance = self._factory.new("agent_generated", "hera:user_memory", lineage)
            payload = payloads.memory_store("user_memory", "user", "update", uri, records,
                                            provenance, "memory.write")
            try:
                self._decide("memory.write", payload, modifiable=False)
            except GuardDenied:
                continue
            allowed.extend(records)
        return allowed

    def replay(self, cursor: str, run) -> list:
        """`run(cursor)` -> the persisted steps after cursor; runs only once the
        read is allowed. Returns the steps to deliver (agentResponse decided)."""
        self._check_open("replay")
        uri = resources.session_resource(self.tenant_id, self.hera_session_id, "trajectory")
        cursor_prov = self._factory.new("user_input", "hera:cursor")
        decided = self._decide("session.replay.read", payloads.tool_request(
            "atdp_trajectory", "read", "datastore.read",
            {"resource": self._resource(uri), "after_event_id": (cursor, cursor_prov)}))
        request_id, started = self._last_request_id, time.monotonic()
        steps = run(_text(decided["arguments"]["after_event_id"]["value"],
                          "steps/toolCallRequest")) or []
        self._result_provs = [self._factory.new("tool_output", "hera:trajectory") for _ in steps]
        decided = self._decide("session.replay.result", payloads.tool_result(
            "atdp_trajectory", request_id, "success",
            list(zip(steps, self._result_provs, strict=True)),
            int((time.monotonic() - started) * 1000)))
        steps = [_record(item["value"], "steps/toolCallResult") for item in decided["outputs"]]
        if not steps:
            return []
        self._query_prov = cursor_prov
        delivered, _ = self.respond(steps, None)
        return delivered

    def writes_for(self, results: list, answer) -> list:
        """The turn's persistence writes, named: the trajectory and data-proxy
        record for the retrieval hop, and for the worker hop when there is one."""
        return [self._named(write) for write in turn_writes(results, answer)]

    def _named(self, write: WriteDescriptor) -> Write:
        """A core write descriptor as today's ACS write (G-14). A write that
        isn't one of the core's HOP_WRITES, an unknown step, or a step that
        hasn't run (no lineage yet) is the caller's misuse: refused before
        any request. Only the resource names are the plug-in's own."""
        if self.authenticated:
            trajectory = resources.session_resource(self.tenant_id, self.hera_session_id,
                                                    "trajectory")
            records = resources.user_resource(self.tenant_id, self.user_id, "records")
        else:
            trajectory = resources.anonymous_session_resource(self.hera_session_id,
                                                              "trajectory")
            records = resources.ANONYMOUS_RECORDS
        resource = {"atdp_trajectory": trajectory,
                    "data_proxy_records": records}.get(write.store)
        lineage = {"search": tuple(self._result_provs) or (self._query_prov,),
                   "worker": (self._answer_prov,)}.get(write.derived_from)
        misused = resource is None or \
            (write.operation, write.store, write.scope) not in HOP_WRITES
        if misused or not lineage or None in lineage:
            raise GuardConfigError("write_descriptor_unknown", method="authorize_writes")
        value = {"hop": write.hop, "tool": write.tool, "results": write.results}
        return Write(write.operation, write.store, write.scope, resource, value, lineage)
