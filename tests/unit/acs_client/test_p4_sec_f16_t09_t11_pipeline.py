# component: p4_security_test_suite
# role: acs_f16_t09_t11_guarded_query_path_tests
# consumes: guardian/shared/query_pipeline.py, guardian/shared/acs_client, guardian/acs_guardian
# produces: pytest_results
# db_role: none (tmp storage and tmp Guardian stores only)

"""F16-T09 to T11 and T14 on HERA's real query path: the hooks fire in order
on every guarded turn (C-14 to C-21, S-01), each protected effect waits for
its decision (C-42), and a DENY or a decision failure at any position stops
that effect and everything after it, with no write and no partial write
(FC7 per class; the effect-based mapping, AD-9 as settled). Also: the
served-model change (Inspect-Dynamic), user-memory groups by provenance,
the route's 403/503 before any SSE frame, the guarded replay, and a static
check that no protected primitive has an unguarded caller (no bypass)."""

import asyncio
import json
import re
import sqlite3
from pathlib import Path

import pytest

from guardian.acs_guardian.store import tenant_file_name
from guardian.shared import query_pipeline
from guardian.shared.acs_client import guard as guard_module
from guardian.shared.acs_client.agbom import worker_component
from guardian.shared.acs_client.errors import GuardDenied, GuardUnavailable
from guardian.shared.atdp_logger import ATDPTrajectoryLogger
from guardian.shared.data_proxy import AgenticDataProxy
from guardian.shared.llm_response import LLMResponse
from guardian.shared.model_host.provenance import (
    ExecutionProvenance,
    ModelIdentity,
    RuntimeIdentity,
    ServingConfig,
)
from guardian.shared.query_worker_hop import WorkerAnswer
from guardian.shared.verified_run import new_run
from tests.unit.acs_client.acs_support import Override, make_guardian, serve, url

TENANT, USER, SESSION = "tenant-f16p", "user-f16p", "session-f16p"
WEIGHTS = "a" * 64
KEY = "ornith-test@q6_k"


def answer(text="A synthetic answer.", weights=WEIGHTS):
    record = ExecutionProvenance(
        role="worker", requested_key=KEY, served_key=KEY, served_identity=ModelIdentity(weights),
        serving_configuration=ServingConfig(8192, "f16", "gen"),
        runtime=RuntimeIdentity("llama-server", "b11228", None), weights_basis="verified")
    response = LLMResponse(content=text, model_id=KEY, base_url="http://127.0.0.1:8090",
                           prompt_tokens=3, completion_tokens=2, latency_ms=1.0,
                           provenance_hash="d" * 64, timestamp="2026-10-20T00:00:00Z",
                           provenance=record, request_sha256="b" * 64, input_truncated=False,
                           finish_reason="stop", runtime_fingerprint="b11228-4364bf723")
    return WorkerAnswer(response, new_run())


class Effects:
    """Tripwires on every protected effect of a turn."""

    def __init__(self, monkeypatch, storage: Path, served_weights=WEIGHTS):
        self.memory_reads = self.searches = self.model_calls = self.memory_writes = 0
        self.writes = 0
        self.memory_records = []
        self.storage = storage
        effects = self
        real_log, real_intercept = ATDPTrajectoryLogger.log_step, AgenticDataProxy.intercept_step

        def log_step(logger, *args, **kwargs):
            effects.writes += 1
            return real_log(logger, *args, **kwargs)

        def intercept_step(proxy, *args, **kwargs):
            effects.writes += 1
            return real_intercept(proxy, *args, **kwargs)
        monkeypatch.setattr(ATDPTrajectoryLogger, "log_step", log_step)
        monkeypatch.setattr(AgenticDataProxy, "intercept_step", intercept_step)
        real_turn_memory, real_apply = query_pipeline.turn_memory, query_pipeline.apply_turn_records

        class Search:
            def text_search(self, query, top_k=5):
                effects.searches += 1
                return [{"title": "doc-1", "snippet": "I prefer short answers. Paris is big."}]

        def turn_memory(storage_dir, tenant_id, user_id):
            effects.memory_reads += 1
            return real_turn_memory(storage, tenant_id, user_id)

        def ask(worker, query, results):
            effects.model_calls += 1
            return answer(weights=served_weights)

        def apply(engine, tenant_id, user_id, records):
            effects.memory_writes += len(records)
            effects.memory_records.extend(records)
            return real_apply(engine, tenant_id, user_id, records)
        monkeypatch.setattr(query_pipeline, "_search_engine", Search())
        monkeypatch.setattr(query_pipeline, "turn_memory", turn_memory)
        monkeypatch.setattr(query_pipeline, "ask_worker", ask)
        monkeypatch.setattr(query_pipeline, "apply_turn_records", apply)
        monkeypatch.setattr(query_pipeline, "governed_worker_client", lambda *a: object())
        monkeypatch.setattr(guard_module, "resolve_worker", lambda factory: worker_component(
            key=KEY, digest=WEIGHTS, context_window=8192, endpoint="http://127.0.0.1:8090",
            factory=factory))



def run_turn(storage, query="I prefer short answers. What is Paris?"):
    return query_pipeline._run_pipeline_sync(query, TENANT, SESSION, str(storage), user_id=USER,
                                             permitted_tools=["text_search", "summarize"],
                                             authenticated=True)


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "guardian")

    def env(port):
        monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(port))
        monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
        monkeypatch.setenv("GUARDIAN_ACS_AUDIT_DIR", str(tmp_path / "audit"))
    return guardian, env


def _step_types(guardian):
    connection = sqlite3.connect(guardian.root / "store" / tenant_file_name(TENANT))
    rows = connection.execute("SELECT s.session_id, s.opened_at FROM sessions s"
                              " ORDER BY s.opened_at").fetchall()
    connection.close()
    return [[e["step_type"] for e in guardian.store.entries(TENANT, sid)] for sid, _ in rows]


def test_every_hook_fires_in_order_on_a_guarded_worker_turn(tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    with serve(guardian.core) as port:
        env(port)
        steps = run_turn(effects.storage)
    assert len(steps) == 2 and effects.model_calls == 1 and effects.searches == 1
    types = _step_types(guardian)[0]
    assert types[:12] == [
        "steps/sessionStart", "agbom/snapshot", "steps/turnStart", "steps/userMessage",
        "steps/toolCallRequest", "steps/memoryContextRetrieval", "steps/toolCallRequest",
        "steps/knowledgeRetrieval", "agbom/changed", "steps/toolCallRequest",
        "steps/toolCallResult", "steps/agentResponse"]
    # the 4 writes, then the 2 user-memory groups: every one decided before any write
    assert types[12:-2] == ["steps/memoryStore"] * 6
    assert types[-2:] == ["steps/turnEnd", "steps/sessionEnd"]
    from guardian.acs_guardian.chain_verify import verify_session_chain
    sessions = sqlite3.connect(guardian.root / "store" / tenant_file_name(TENANT)).execute(
        "SELECT session_id, status FROM sessions").fetchall()
    assert sessions[0][1] == "sealed"
    assert verify_session_chain(guardian.store, TENANT, sessions[0][0])["ok"]


def test_user_memory_keeps_the_users_records_and_defers_the_retrieved_ones(
        tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    with serve(guardian.core) as port:
        env(port)
        run_turn(effects.storage)
    decisions = sqlite3.connect(guardian.root / "store" / tenant_file_name(TENANT)).execute(
        "SELECT decision FROM entries WHERE entry_json LIKE '%memoryStore%'").fetchall()
    assert ("defer",) in decisions  # the agent-derived (retrieved) group
    origins = {json.loads(r["metadata_json"])["origin"] for r in effects.memory_records}
    assert origins == {"user"}  # only the user's own group was written; the deferred one wasn't


POSITIONS = [  # (method, nth, effects that must NOT have happened)
    ("steps/sessionStart", 1, {"memory_reads", "searches", "model_calls", "writes"}),
    ("agbom/snapshot", 1, {"memory_reads", "searches", "model_calls", "writes"}),
    ("steps/turnStart", 1, {"memory_reads", "searches", "model_calls", "writes"}),
    ("steps/userMessage", 1, {"memory_reads", "searches", "model_calls", "writes"}),
    ("steps/toolCallRequest", 1, {"memory_reads", "searches", "model_calls", "writes"}),
    ("steps/memoryContextRetrieval", 1, {"searches", "model_calls", "writes"}),
    ("steps/toolCallRequest", 2, {"searches", "model_calls", "writes"}),
    ("steps/knowledgeRetrieval", 1, {"model_calls", "writes"}),
    ("agbom/changed", 1, {"model_calls", "writes"}),
    ("steps/toolCallRequest", 3, {"model_calls", "writes"}),
    ("steps/toolCallResult", 1, {"writes"}),
    ("steps/agentResponse", 1, {"writes"}),
    ("steps/memoryStore", 1, {"writes"}),
    ("steps/memoryStore", 4, {"writes"}),
    ("steps/turnEnd", 1, {"writes"}),  # before the commit point (review finding 3)
    ("steps/sessionEnd", 1, {"writes"}),
]


@pytest.mark.parametrize("verdict", ["deny", "error"])
@pytest.mark.parametrize("method, nth, untouched", POSITIONS,
                         ids=[f"{m.split('/')[1]}-{n}" for m, n, _ in POSITIONS])
def test_a_deny_or_failure_at_any_hook_stops_the_effect_and_writes_nothing(
        tmp_path, monkeypatch, guarded, verdict, method, nth, untouched):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    Override(guardian, method, "deny", nth=nth,
             raise_error=RuntimeError("synthetic") if verdict == "error" else None)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied if verdict == "deny" else GuardUnavailable):
            run_turn(effects.storage)
    seen = {"memory_reads": effects.memory_reads, "searches": effects.searches,
            "model_calls": effects.model_calls, "writes": effects.writes}
    assert {name for name in untouched if seen[name]} == set()
    assert effects.memory_writes == 0


def test_a_modify_on_a_write_is_refused_and_recorded(tmp_path, monkeypatch, guarded):
    """A MODIFY can't be mapped back onto an ATDP write: the client refuses it
    (fail closed) and records its own refusal beside the verdict (S-04)."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    Override(guardian, "steps/memoryStore", "modify", nth=1, extra={
        "modifications": {"redactions": [{"path": "/content/value/hop"}]}})
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied, match="modify_not_applicable"):
            run_turn(effects.storage)
    assert effects.writes == 0
    records = [json.loads(line) for path in (tmp_path / "audit").glob("*.jsonl")
               for line in path.read_text(encoding="utf-8").splitlines()]
    refused = [r for r in records if r["outcome"] == "client_refused"]
    assert [(r["operation"], r["reason"]) for r in refused] == [
        ("trajectory.append", "modify_not_applicable")]


@pytest.mark.parametrize("method", ["steps/turnEnd", "steps/sessionEnd"])
def test_a_deny_at_the_turns_end_withholds_the_answer(tmp_path, monkeypatch, guarded, method):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    Override(guardian, method, "deny")
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied):
            run_turn(effects.storage)
    assert effects.writes == 0 and effects.memory_writes == 0


def test_a_served_model_change_is_reported_and_decided(tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage", served_weights="b" * 64)
    with serve(guardian.core) as port:
        env(port)
        run_turn(effects.storage)
    assert "agbom/changed" in _step_types(guardian)[0]


def test_a_change_to_a_model_off_the_allowlist_stops_the_turn(tmp_path, monkeypatch):
    from guardian.acs_guardian.bundle import BundleConfig
    guardian = make_guardian(tmp_path / "g", bundle=BundleConfig(
        allowed_model_digests=frozenset({WEIGHTS})))
    effects = Effects(monkeypatch, tmp_path / "storage", served_weights="c" * 64)
    with serve(guardian.core) as port:
        monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(port))
        monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
        with pytest.raises(GuardDenied):
            run_turn(effects.storage)
    assert effects.model_calls == 1 and effects.writes == 0


def test_the_route_answers_403_or_503_before_any_sse_frame(tmp_path, monkeypatch, guarded):
    from fastapi.testclient import TestClient

    from guardian.query_api.service import app
    guardian, env = guarded
    Override(guardian, "steps/agentResponse", "deny")
    client = TestClient(app)
    body = {"query": "synthetic", "tenant_id": "t-route"}
    with serve(guardian.core) as port:
        env(port)
        denied = client.post("/query/stream", json=body, headers={"x-client-id": "f16-a"})
    assert denied.status_code == 403 and "event: step" not in denied.text
    monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(1))
    down = client.post("/query/stream", json=body, headers={"x-client-id": "f16-b"})
    assert down.status_code == 503 and "event: step" not in down.text


def test_reconnection_replay_is_guarded(tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")

    async def stream(cursor):
        return [chunk async for chunk in query_pipeline.stream_query_trajectory(
            "q", TENANT, SESSION, str(effects.storage), user_id=USER, last_event_id=cursor,
            authenticated=True, permitted_tools=["text_search", "summarize"])]
    with serve(guardian.core) as port:
        env(port)
        first = run_turn(effects.storage)
        replayed = asyncio.run(stream(str(first[0]["step_id"] - 1)))
        assert replayed and effects.searches == 1  # served from the store, not re-run
        Override(guardian, "steps/agentResponse", "deny")
        with pytest.raises(GuardDenied):
            asyncio.run(stream(str(first[0]["step_id"] - 1)))
    replays = [t for t in _step_types(guardian)[1:] if "steps/userMessage" not in t]
    assert replays and all(t[3] == "steps/toolCallRequest" and t[4] == "steps/toolCallResult"
                           for t in replays)


PROTECTED = {  # primitive -> the only package modules that may call it
    r"\.text_search\(": {"guardian/shared/query_pipeline.py", "guardian/search_worker/service.py",
                         "guardian/shared/dmoe_injector.py", "guardian/shared/research_bridge.py",
                         "guardian/shared/search_tools.py"},
    r"\bask_worker\(": {"guardian/shared/query_pipeline.py", "guardian/shared/query_worker_hop.py"},
    r"\bturn_memory\(": {"guardian/shared/query_pipeline.py", "guardian/shared/query_memory.py"},
    r"\bapply_turn_records\(": {"guardian/shared/query_pipeline.py",
                                "guardian/shared/query_memory.py"},
    r"\breplay_persisted_turn\(": {"guardian/shared/acs_client/replay.py",
                                   "guardian/shared/query_session.py"},
    r"\blog_worker_step\(": {"guardian/shared/query_pipeline.py",
                             "guardian/shared/query_worker_hop.py"},
}


def test_no_protected_primitive_has_an_unguarded_caller():
    root = Path(__file__).resolve().parents[3]
    for pattern, allowed in PROTECTED.items():
        callers = {path.relative_to(root).as_posix() for path in (root / "guardian").rglob("*.py")
                   if re.search(pattern, path.read_text(encoding="utf-8"))}
        assert callers <= allowed, (pattern, callers - allowed)
    source = (root / "guardian/shared/query_pipeline.py").read_text(encoding="utf-8")
    assert "guard.search(" in source and "guard.worker(" in source
    assert "guard.read_memory(" in source and "guard.authorize_writes(" in source
    assert "guard.memory_records(" in source and "guarded_replay" in source
