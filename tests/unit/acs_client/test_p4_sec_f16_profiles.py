# component: p4_security_test_suite
# role: acs_f16_profile_tests
# consumes: guardian/acs_guardian (agbom, policy_inspect, trace), guardian/shared/acs_client
# produces: pytest_results
# db_role: none (tmp stores only)

"""The applicable profiles beyond Core: ACS-Provenance (T15), ACS-Inspect and
Inspect-Dynamic (T13, T14), ACS-Trace (T17) and ACS-Audit (T16, with the
chain tests); the HERA failure-policy registry and decision record (T08);
design principle 2 (the agent never sees hooks)."""

import json

import pytest

from guardian.acs_guardian.agbom import apply_change, to_cyclonedx
from guardian.acs_guardian.bundle import BundleConfig
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.hooks import DATA_BEARING, HOOK_SCHEMAS, validate_hook_payload
from guardian.shared.acs.schemas import validator
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.agbom import build_agbom, changed_payload
from guardian.shared.acs_client.classes import OPERATIONS, classify
from guardian.shared.acs_client.errors import GuardDenied
from guardian.shared.acs_client.provenance import ProvenanceFactory
from tests.unit.acs_client.acs_support import (
    TENANT,
    make_guardian,
    opened,
    session,
    worker_component,
)

CANARY = "CANARY-f16-secret-value"


# ---------------------------------------------------------- ACS-Provenance
def test_every_hera_payload_validates_against_the_strict_schema():
    factory = ProvenanceFactory()
    query = factory.new("user_input", "hera:query")
    result = factory.new("retrieved", "hera:corpus:t")
    answer = factory.new("agent_generated", "model:" + "a" * 64, (query, result))
    samples = {
        "steps/userMessage": payloads.user_message("q", query),
        "steps/toolCallRequest": payloads.tool_request(
            "summarize", "generate", "model.generate",
            {"query": ("q", query), "evidence": ("e", result)}),
        "steps/toolCallResult": payloads.tool_result("summarize", "11111111-2222-4333-8444-"
                                                     "555555555555", "success", [("a", answer)], 1),
        "steps/knowledgeRetrieval": payloads.knowledge_retrieval("q", query, [{"t": 1}],
                                                                 [result]),
        "steps/memoryContextRetrieval": payloads.memory_context("m", result),
        "steps/agentResponse": payloads.agent_response([("a", answer)]),
        "steps/memoryStore": payloads.memory_store("user_memory", "user", "update", "hera://x",
                                                   [], answer, "memory.write"),
    }
    assert set(samples) == DATA_BEARING
    for method, payload in samples.items():
        validate_hook_payload(method, payload, strict=True)
        stripped = json.loads(json.dumps(payload).replace('"provenance"', '"x_dropped"'))
        with pytest.raises(AcsError):  # partial population is non-conformant
            validate_hook_payload(method, stripped, strict=True)


def test_the_guardian_refuses_a_payload_without_provenance(tmp_path):
    from guardian.shared.acs.builders import build_request
    from guardian.shared.acs.signing import sign_request
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    request = sign_request(build_request(
        envelope_id=99, method="steps/userMessage", session_id=channel.session_id,
        agent_id="hera-query-api", payload={"content": [{"type": "text", "value": "q"}]},
        tenant_id=TENANT, metadata={"turn_id": turn, "session_state": {"chain_hash": channel.head},
                                    "user_context": {"user_id": "user-f16"}}),
        key_id=channel.key_id, ikm=channel._ikm)
    reply = json.loads(guardian.core.handle(json.dumps(request).encode()))
    assert reply["error"]["code"] == -32602


def test_model_text_cant_author_its_own_provenance(tmp_path):
    """Provenance comes from where data crossed in (P12), never from content:
    an answer that *contains* provenance-shaped JSON is still model output."""
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    query = factory.new("user_input", "hera:query")
    channel.step(classify("user.message"), payloads.user_message("q", query), turn_id=turn)
    forged_text = json.dumps({"provenance_id": "pv-1", "origin": "user_input"})
    answer = factory.new("agent_generated", "model:" + "a" * 64, (query,))
    decision = channel.step(classify("response.deliver"),
                            payloads.agent_response([(forged_text, answer)]), turn_id=turn)
    assert decision.decision == "allow"
    entry = guardian.store.entries(TENANT, channel.session_id)[-1]
    assert entry["provenance_summary"]["origins_seen"] == ["agent_generated"]


def test_a_none_producer_is_refused_at_the_handshake(tmp_path):
    from guardian.shared.acs.builders import build_request
    from guardian.shared.acs.signing import sign_request
    guardian = make_guardian(tmp_path)
    channel = session(guardian)
    hello = {"acs_versions_supported": ["0.1.0"], "methods_implemented": ["steps/userMessage"],
             "transports_supported": ["http"], "provenance_producer": "none",
             "profiles_supported": ["acs-core"]}
    request = sign_request(build_request(envelope_id=1, method="handshake/hello",
                                         session_id=channel.session_id, agent_id="a",
                                         payload=hello, tenant_id=TENANT),
                           key_id=channel.key_id, ikm=channel._ikm)
    reply = json.loads(guardian.core.handle(json.dumps(request).encode()))
    assert reply["error"]["code"] == -32002


# ------------------------------------------------- Inspect, Inspect-Dynamic
def test_the_snapshot_matches_the_runtime_inventory():
    factory = ProvenanceFactory()
    worker = worker_component(factory)
    document = build_agbom(agent_id="hera-query-api", authenticated=True, worker=worker,
                           factory=factory, generated_at="2026-10-20T00:00:00Z")
    assert validator("agbom/document.json").is_valid(document)
    names = {(c["type"], c["name"]) for c in document["components"]}
    assert names == {("tool", "text_search"), ("tool", "summarize"),
                     ("knowledge_source", "hera-shared-corpus"),
                     ("memory_store", "atdp_trajectory"), ("memory_store", "data_proxy_records"),
                     ("memory_store", "user_memory"), ("model", "ornith-test")}
    assert all(c["registration_provenance"]["origin"] == "system" for c in document["components"])
    anonymous = build_agbom(agent_id="a", authenticated=False, worker=None, factory=factory,
                            generated_at="2026-10-20T00:00:00Z")
    assert {c["name"] for c in anonymous["components"]} == {
        "text_search", "hera-shared-corpus", "atdp_trajectory", "data_proxy_records"}


def _snapshot(guardian, document, factory):
    channel = session(guardian)
    channel.handshake()
    caps = payloads.intent_capabilities(tenant_id=TENANT, user_id="user-f16",
                                        hera_session_id="s", authenticated=True,
                                        permitted_tools=["text_search"], worker=False,
                                        replay=False)
    channel.step(classify("session.start"), payloads.session_start(
        user_id="user-f16", tenant_id=TENANT, hera_session_id="s", authenticated=True,
        capabilities=caps, parser_provenance=factory.new("user_input", "x")))
    return channel.step(classify("agbom.snapshot"), {"agbom": document})


@pytest.mark.parametrize("change, code", [
    (lambda d: d["components"][0].pop("registration_provenance"), "provenance_missing"),
    (lambda d: d["components"][-1].update(version="ornith.gguf"), "agbom_model_identity"),
    (lambda d: d["agent"].update(agent_id="someone-else"), "agbom_agent_mismatch"),
])
def test_an_inventory_policy_cant_trust_is_denied(tmp_path, change, code):
    factory = ProvenanceFactory()
    document = build_agbom(agent_id="hera-query-api", authenticated=True,
                           worker=worker_component(factory), factory=factory,
                           generated_at="2026-10-20T00:00:00Z")
    change(document)
    decision = _snapshot(make_guardian(tmp_path), document, factory)
    assert decision.decision == "deny" and code in decision.reason_codes


@pytest.mark.parametrize("bundle, code", [
    (BundleConfig(banned_model_digests=frozenset({"a" * 64})), "banned_component"),
    (BundleConfig(allowed_model_digests=frozenset({"b" * 64})), "model_not_allowed"),
    (BundleConfig(banned_tools=frozenset({"text_search"})), "banned_component"),
])
def test_banned_or_unlisted_components_are_denied(tmp_path, bundle, code):
    factory = ProvenanceFactory()
    document = build_agbom(agent_id="hera-query-api", authenticated=True,
                           worker=worker_component(factory), factory=factory,
                           generated_at="2026-10-20T00:00:00Z")
    decision = _snapshot(make_guardian(tmp_path, bundle=bundle), document, factory)
    assert decision.decision == "deny" and code in decision.reason_codes


def test_a_silent_model_swap_is_denied_and_a_reported_one_decided(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian, worker=worker_component)
    stored = guardian.store.session(TENANT, channel.session_id)["agbom"]
    before = [c for c in stored["components"] if c["type"] == "model"][0]
    query = factory.new("user_input", "hera:query")
    resource = ("hera://model-host/role/worker", factory.new("system", "hera:resource"))
    request = channel.step(classify("model.generate"), payloads.tool_request(
        "summarize", "generate", "model.generate", {"query": ("q", query), "resource": resource}),
        turn_id=turn)
    other = factory.new("agent_generated", "model:" + "b" * 64, (query,))
    silent = channel.step(classify("model.result"), payloads.tool_result(
        "summarize", request.request_id, "success", [("x", other)], 1), turn_id=turn)
    assert silent.decision == "deny" and "agbom_mismatch" in silent.reason_codes
    after = worker_component(factory, digest="b" * 64)
    wrong = channel.step(classify("agbom.change"), changed_payload(
        {**before, "version": "c" * 64}, after, request.request_id), turn_id=turn)
    assert wrong.decision == "deny" and "agbom_change_invalid" in wrong.reason_codes
    reported = channel.step(classify("agbom.change"), changed_payload(before, after,
                                                                       request.request_id),
                            turn_id=turn)
    assert reported.decision == "allow"
    again = factory.new("agent_generated", "model:" + "b" * 64, (query,))
    assert channel.step(classify("model.result"), payloads.tool_result(
        "summarize", request.request_id, "success", [("x", again)], 1),
        turn_id=turn).decision == "allow"
    stored = guardian.store.session(TENANT, channel.session_id)["agbom"]
    assert [c["version"] for c in stored["components"] if c["type"] == "model"] == ["b" * 64]


def test_the_guardian_serialises_the_agbom_to_cyclonedx(tmp_path, capsys):
    from guardian.acs_guardian.__main__ import main
    factory = ProvenanceFactory()
    document = build_agbom(agent_id="hera-query-api", authenticated=True,
                           worker=worker_component(factory), factory=factory,
                           generated_at="2026-10-20T00:00:00Z")
    bom = to_cyclonedx(document, generator_version="1")
    assert bom["bomFormat"] == "CycloneDX" and bom["specVersion"] == "1.6"
    by_ref = {c["bom-ref"]: c for c in bom["components"]}
    assert by_ref["urn:hera:model:worker"]["type"] == "machine-learning-model"
    assert by_ref["urn:hera:model:worker"]["version"] == "a" * 64
    assert by_ref["urn:hera:tool:text_search"]["type"] == "application"
    assert {"name": "acs:provenance:origin", "value": "system"} in by_ref[
        "urn:hera:tool:text_search"]["properties"]
    assert to_cyclonedx(document, generator_version="1") == bom  # deterministic
    guardian = make_guardian(tmp_path)
    channel, _, _ = opened(guardian)
    assert main(["agbom", "--store", str(tmp_path / "store"), "--tenant", TENANT,
                 "--session", channel.session_id]) == 0
    assert json.loads(capsys.readouterr().out)["specVersion"] == "1.6"


def test_apply_change_refuses_unknown_or_duplicate_components():
    from guardian.acs_guardian.agbom import AgbomFault
    document = {"components": [{"id": "x", "type": "tool"}]}
    with pytest.raises(AgbomFault):
        apply_change(document, {"diff": {"removed": [{"id": "y", "type": "tool"}]}})
    with pytest.raises(AgbomFault):
        apply_change(document, {"diff": {"added": [{"id": "x", "type": "tool"}]}})
    assert apply_change(document, {"diff": {"removed": [{"id": "x", "type": "tool"}]}}) == {
        "components": []}


# -------------------------------------------------------------- ACS-Trace
def test_every_step_and_decision_is_traced_without_content(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    query = factory.new("user_input", "hera:query")
    channel.step(classify("user.message"), payloads.user_message(CANARY, query), turn_id=turn)
    channel.step(classify("user.message"), payloads.user_message(
        CANARY, factory.new("retrieved", "x")), turn_id=turn)
    guardian.trace.flush()
    text = (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line) for line in text.splitlines()]
    assert CANARY not in text
    findings = [e for e in events if e["class_uid"] == 2004]
    steps = [e for e in events if e["class_uid"] != 2004]
    assert len(findings) == len(steps) == 5
    assert [f["verdict"] for f in findings][-2:] == ["allow", "deny"]
    assert findings[-1]["severity_id"] == 4 and findings[-2]["severity_id"] == 1
    assert all(f["unmapped"]["acs.evaluator"] == "deterministic" for f in findings)
    user = [e for e in steps if e["unmapped"]["acs.method"] == "steps/userMessage"][0]
    assert user["class_uid"] == 6002 and user["unmapped"]["acs.content.types"] == ["text"]
    assert {"name": "acs_provenance_origin", "value": "user_input"} in user["enrichments"]
    start = [e for e in steps if e["unmapped"]["acs.method"] == "steps/sessionStart"][0]
    assert start["class_uid"] == 3002 and start["unmapped"]["acs.session.id"]


# ------------------------------------------------- T08 registry and audit
def test_every_operation_is_classified_and_unknown_ones_are_denied():
    assert {op.op_class for op in OPERATIONS.values()} == {
        "identity_authorization", "component_change", "protected_read", "side_effect",
        "response_delivery", "state_write", "audit_trace_emission"}
    assert all(op.method in HOOK_SCHEMAS for op in OPERATIONS.values() if op.method)
    with pytest.raises(GuardDenied, match="unclassified_operation"):
        classify("filesystem.delete")
    with pytest.raises(GuardDenied):
        classify("audit.emit")  # degrade-safe: never a Guardian-gated step


def test_the_guard_refuses_an_unclassified_operation_before_sending(tmp_path, monkeypatch):
    from guardian.shared.acs_client import guard as guard_module
    from tests.unit.acs_client.acs_support import InProcessTransport
    guardian = make_guardian(tmp_path)
    transport = InProcessTransport(guardian.core)
    monkeypatch.setattr(guard_module, "HttpTransport", lambda *args: transport)
    monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
    with pytest.raises(GuardDenied, match="unclassified_operation"):
        with guard_module.guarded_turn(tenant_id="anonymous", user_id="anonymous",
                                       hera_session_id="s", authenticated=False,
                                       permitted_tools=["text_search"], worker=False) as turn:
            before = len(transport.sent)
            try:
                turn._decide("filesystem.delete", {"path": "/etc/passwd"})
            finally:
                assert len(transport.sent) == before  # nothing reached the Guardian


def test_the_decision_record_carries_no_content_or_secret(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    channel.step(classify("user.message"), payloads.user_message(
        CANARY, factory.new("user_input", "hera:query")), turn_id=turn)
    records = [json.loads(line) for path in (tmp_path / "audit").glob("*.jsonl")
               for line in path.read_text(encoding="utf-8").splitlines()]
    text = json.dumps(records)
    assert CANARY not in text and channel.key_id not in text.replace('"key_id"', "")
    last = records[-1]
    assert last["operation"] == "user.message" and last["op_class"] == "identity_authorization"
    assert last["outcome"] == "allow" and last["chain_hash"] == channel.head
    assert last["fallback"] == "none"


def test_the_worker_prompt_carries_no_hook_data(tmp_path, monkeypatch):
    """Design principle 2 (§1): the agent has no knowledge of hooks."""
    from guardian.shared import search_tools
    from guardian.shared.query_worker_hop import ask_worker
    seen = {}

    def summarize_response(self, text, query, model=None, sampling=None):
        seen["prompt"] = (text, query)
        raise RuntimeError("stop here")
    monkeypatch.setattr(search_tools.SearchEngine, "summarize_response", summarize_response)
    with pytest.raises(RuntimeError):
        ask_worker(object(), "the question", [{"title": "t", "snippet": "s"}])
    flat = json.dumps(seen["prompt"])
    assert not any(word in flat for word in ("provenance", "steps/", "acs", "chain_hash"))
