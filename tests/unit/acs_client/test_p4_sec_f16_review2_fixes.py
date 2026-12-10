# component: p4_security_test_suite
# role: acs_f16_second_review_fix_tests
# consumes: guardian/shared/query_pipeline.py, guardian/shared/acs_client, guardian/acs_guardian
# produces: pytest_results
# db_role: none (tmp storage, tmp audit and tmp Guardian stores only)

"""Regression tests for the second F16 `/code-review high` of 2026-10-20,
findings R2-1, R2-2, R2-9, and R2-4 to R2-8 and R2-10 (decomposition
§I.20.13). Each test marked "before the fix" fails on the code before its
fix; the others pin the behaviour the fix had to keep (fail-closed, nothing
written) or, for R2-7 (a docstring fix), the guarantee it now states."""

import json
import threading

import pytest

from guardian.acs_guardian import store as store_module
from guardian.shared import query_memory, query_pipeline
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs_client import guard as guard_module
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.agbom import build_agbom
from guardian.shared.acs_client.audit import audit_log
from guardian.shared.acs_client.classes import classify
from guardian.shared.acs_client.errors import GuardDenied, GuardUnavailable
from guardian.shared.acs_client.provenance import ProvenanceFactory
from guardian.shared.acs_client.replay import guarded_replay
from guardian.shared.atdp_logger import ATDPTrajectoryLogger
from guardian.shared.request_cancel import CancelToken, RequestCancelled
from tests.unit.acs_client.acs_support import (
    HERA_SESSION,
    InProcessTransport,
    Override,
    make_guardian,
    opened,
    serve,
    session,
)
from tests.unit.acs_client.acs_support import TENANT as GUARDIAN_TENANT
from tests.unit.acs_client.acs_support import USER as GUARDIAN_USER
from tests.unit.acs_client.test_p4_sec_f16_review_fixes import _env, _statuses
from tests.unit.acs_client.test_p4_sec_f16_t09_t11_pipeline import (
    SESSION,
    TENANT,
    USER,
    Effects,
    run_turn,
)

SECRET = "AKIA" + "ABCDEFGHIJKLMNOP"  # AWS access key id shape (bundle SECRET_PATTERNS)


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "guardian")
    return guardian, lambda port: _env(monkeypatch, guardian, port, tmp_path)


def _secret_memory(monkeypatch):
    """The user's memory context carries a secret-shaped token."""
    read = query_pipeline.turn_memory  # Effects' counting wrapper over the real read
    monkeypatch.setattr(query_pipeline, "turn_memory", lambda storage, tenant, user: (
        read(storage, tenant, user)[0], f"profile: my key is {SECRET}"))


# R2-1: the live turn's memory context is decided before delivery ----------
def test_r2_1_live_memory_context_is_redacted_before_delivery(tmp_path, monkeypatch, guarded):
    """Before the fix the hop-0 step carried the raw context to the client."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    _secret_memory(monkeypatch)
    with serve(guardian.core) as port:
        env(port)
        steps = run_turn(effects.storage)
    delivered = steps[0]["metadata"]["memory_context"]
    assert SECRET not in delivered and "[REDACTED]" in delivered
    assert SECRET not in json.dumps(steps)
    logged = ATDPTrajectoryLogger(session_id=SESSION, tenant_id=TENANT,
                                  storage_dir=str(effects.storage))
    assert logged.get_step(0)["metadata"]["memory_context"] == delivered  # what was delivered


def test_r2_1_live_delivery_and_reconnect_replay_agree(tmp_path, monkeypatch, guarded):
    """Before the fix the live step held the secret and the replay a mask."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    _secret_memory(monkeypatch)
    with serve(guardian.core) as port:
        env(port)
        live = run_turn(effects.storage)
        replayed = guarded_replay(SESSION, TENANT, str(effects.storage),
                                  str(live[0]["step_id"] - 1), USER)
    assert replayed and replayed[0]["metadata"]["memory_context"] == \
        live[0]["metadata"]["memory_context"]


def test_r2_1_the_memory_context_is_part_of_the_delivery_decision(
        tmp_path, monkeypatch, guarded):
    """agentResponse carries the context as read (the Guardian decides that
    value); before the fix it carried only the results and the answer."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    seen = []
    real = guard_module.TurnGuard._decide

    def recording(guard, name, payload, **kwargs):
        if name == "response.deliver":
            seen.append([item["value"] for item in payload["content"]])
        return real(guard, name, payload, **kwargs)
    monkeypatch.setattr(guard_module.TurnGuard, "_decide", recording)
    _secret_memory(monkeypatch)
    with serve(guardian.core) as port:
        env(port)
        run_turn(effects.storage)
    assert seen and seen[0][-1] == f"profile: my key is {SECRET}"


# R2-2: the commit point comes before the Guardian's close-out -------------
class _Recorded(InProcessTransport):
    """The real Guardian in process, recording each turnEnd and sessionEnd
    payload, and cancelling the turn's token after the answer to `cut_after`."""

    def __init__(self, core, token, cut_after):
        super().__init__(core)
        self.token, self.cut_after, self.closing = token, cut_after, []

    def exchange(self, body, *, timeout_s, cancel=None):
        reply = super().exchange(body, timeout_s=timeout_s, cancel=cancel)
        params = json.loads(body)["params"]
        method = json.loads(body)["method"]
        if method in ("steps/turnEnd", "steps/sessionEnd"):
            self.closing.append((method, params["payload"].get("outcome")
                                 or params["payload"]["reason"]))
        if method == self.cut_after:
            self.token.cancel()
        return reply


def _cut_turn(tmp_path, monkeypatch, guardian, cut_after):
    effects = Effects(monkeypatch, tmp_path / "storage")
    token = CancelToken()
    transport = _Recorded(guardian.core, token, cut_after)
    monkeypatch.setattr(guard_module, "HttpTransport", lambda *args: transport)
    monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
    monkeypatch.setenv("GUARDIAN_ACS_AUDIT_DIR", str(tmp_path / "audit"))
    run = lambda: query_pipeline._run_pipeline_sync(  # noqa: E731
        "I prefer short answers. What is Paris?", TENANT, SESSION, str(effects.storage),
        user_id=USER, permitted_tools=["text_search", "summarize"], authenticated=True,
        cancel=token)
    return effects, token, transport, run


def test_r2_2_a_client_gone_during_the_close_out_still_gets_the_turn_logged(
        tmp_path, monkeypatch, guarded):
    """Before the fix: the chain sealed `completed`, then the commit raised
    RequestCancelled and nothing was written (the chain and store disagreed)."""
    guardian, _ = guarded
    effects, token, transport, run = _cut_turn(tmp_path, monkeypatch, guardian,
                                               "steps/sessionEnd")
    steps = run()
    assert len(steps) == 2 and effects.writes == 4 and token.committed
    assert transport.closing == [("steps/turnEnd", "completed"),
                                 ("steps/sessionEnd", "completed")]
    assert _statuses(guardian) == ["sealed"]


def test_r2_2_a_client_gone_before_the_commit_point_writes_nothing(
        tmp_path, monkeypatch, guarded):
    """Fail-closed kept: abandoned before the commit, the turn writes nothing
    and its session closes `interrupted` / `cancelled`, never `completed`."""
    guardian, _ = guarded
    effects, token, transport, run = _cut_turn(tmp_path, monkeypatch, guardian,
                                               "steps/memoryStore")
    with pytest.raises(RequestCancelled):
        run()
    assert effects.writes == 0 and effects.memory_writes == 0 and not token.committed
    assert transport.closing == [("steps/turnEnd", "interrupted"),
                                 ("steps/sessionEnd", "cancelled")]
    assert _statuses(guardian) == ["sealed"]


@pytest.mark.parametrize("method", ["steps/turnEnd", "steps/sessionEnd"])
def test_r2_2_a_refusal_in_the_close_out_after_the_commit_writes_nothing(
        tmp_path, monkeypatch, guarded, method):
    """The refusal now comes after the commit point (before the fix the token
    was still uncommitted here) and still leaves nothing written."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    token = CancelToken()
    Override(guardian, method, "deny", nth=1)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied):
            query_pipeline._run_pipeline_sync(
                "I prefer short answers. What is Paris?", TENANT, SESSION,
                str(effects.storage), user_id=USER,
                permitted_tools=["text_search", "summarize"], authenticated=True,
                cancel=token)
    assert token.committed and effects.writes == 0 and effects.memory_writes == 0
    assert _statuses(guardian) == ["sealed"]


# R2-9: one AuditLog per directory -----------------------------------------
def test_r2_9_one_audit_log_per_directory(tmp_path):
    first = audit_log(tmp_path / "audit")
    assert audit_log(tmp_path / "audit") is first
    assert audit_log(tmp_path / "other" / ".." / "audit") is first  # the same directory
    assert audit_log(tmp_path / "elsewhere") is not first


def test_r2_9_concurrent_turns_share_the_directorys_audit_log(tmp_path, monkeypatch, guarded):
    """Before the fix each turn built its own AuditLog (and lock)."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    used = []
    real = guard_module.GuardedSession

    def capture(**kwargs):
        used.append(kwargs["audit"])
        return real(**kwargs)
    monkeypatch.setattr(guard_module, "GuardedSession", capture)
    with serve(guardian.core) as port:
        env(port)
        run_turn(effects.storage)
        run_turn(effects.storage)
    assert len(used) == 2 and used[0] is used[1]


def test_r2_9_concurrent_records_stay_whole_lines(tmp_path):
    threads, per_thread = 8, 200
    start = threading.Barrier(threads)

    def turn(index):
        log = audit_log(tmp_path / "audit")  # each turn asks for its own, as guarded_turn does
        start.wait()
        for n in range(per_thread):
            log.record(session_id=f"s-{index}", request_id=f"r-{index}-{n}",
                       operation="corpus.search", outcome="allow", reason="x" * 512)
    workers = [threading.Thread(target=turn, args=(i,)) for i in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    [path] = (tmp_path / "audit").glob("acs-audit-*.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    ids = {json.loads(line)["request_id"] for line in lines}  # every line parses
    assert len(lines) == len(ids) == threads * per_thread
    assert audit_log(tmp_path / "audit").failures == 0


# R2-4: a failed established callback leaves no session behind -----------
def test_r2_4_a_failed_setup_callback_leaves_no_context_open_row_or_pin(tmp_path):
    """Before the fix the engine context and an `open` store row survived."""
    guardian = make_guardian(tmp_path / "guardian")

    def broken(session_id, key_id):
        raise RuntimeError("synthetic setup failure")
    guardian.engine.on_established.append(broken)  # after the binding's pin
    channel = session(guardian)
    with pytest.raises(GuardUnavailable):
        channel.handshake()
    assert channel.session_id not in guardian.engine._contexts
    assert guardian.store.session(GUARDIAN_TENANT, channel.session_id)["status"] == "setup_failed"
    assert guardian.binding.pinned(channel.session_id) is None


# R2-5: an AgBOM step and its document commit in one transaction ----------
def _started(guardian):
    channel, factory = session(guardian), ProvenanceFactory()
    channel.handshake()
    caps = payloads.intent_capabilities(tenant_id=GUARDIAN_TENANT, user_id=GUARDIAN_USER,
                                        hera_session_id=HERA_SESSION, authenticated=True,
                                        permitted_tools=("text_search",), worker=False,
                                        replay=False)
    assert channel.step(classify("session.start"), payloads.session_start(
        user_id=GUARDIAN_USER, tenant_id=GUARDIAN_TENANT, hera_session_id=HERA_SESSION,
        authenticated=True, capabilities=caps,
        parser_provenance=factory.new("user_input", "hera:jwt"))
    ).decision == "allow"
    document = build_agbom(agent_id="hera-query-api", authenticated=True, worker=None,
                           factory=factory, generated_at="2026-10-20T00:00:00Z")
    return channel, document


def test_r2_5_the_agbom_is_stored_with_its_chained_allow(tmp_path, monkeypatch):
    """Before the fix a separate `set_agbom` transaction followed the chained
    `allow`; its failure answered -32603 over an entry already chained."""
    guardian = make_guardian(tmp_path / "guardian")

    def broken(*args, **kwargs):
        raise store_module.StoreError("synthetic second transaction")
    monkeypatch.setattr(guardian.store, "set_agbom", broken, raising=False)
    channel, factory, _ = opened(guardian)
    entries = guardian.store.entries(GUARDIAN_TENANT, channel.session_id)
    assert [e["step_type"] for e in entries][1] == "agbom/snapshot"
    stored = guardian.store.session(GUARDIAN_TENANT, channel.session_id)["agbom"]
    assert stored is not None and stored == guardian.engine._contexts[channel.session_id].agbom


def test_r2_5_a_failed_agbom_write_chains_nothing_and_changes_nothing(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "guardian")
    channel, document = _started(guardian)
    real = store_module.canonicalize

    def failing(value):
        if type(value) is dict and "agbom_version" in value:
            raise AcsError("internal.unexpected")
        return real(value)
    monkeypatch.setattr(store_module, "canonicalize", failing)
    with pytest.raises(GuardUnavailable, match="-32603"):
        channel.step(classify("agbom.snapshot"), {"agbom": document})
    steps = [e["step_type"] for e in guardian.store.entries(GUARDIAN_TENANT, channel.session_id)]
    assert steps == ["steps/sessionStart"]
    assert guardian.store.session(GUARDIAN_TENANT, channel.session_id)["agbom"] is None
    assert guardian.engine._contexts[channel.session_id].agbom is None


# R2-6: a MODIFY can't turn a whole result into a non-object --------------
@pytest.mark.parametrize("method, path", [("steps/knowledgeRetrieval", "/results/0/value"),
                                          ("steps/agentResponse", "/content/0/value")])
def test_r2_6_a_modify_replacing_a_whole_result_is_refused(tmp_path, monkeypatch, guarded,
                                                           method, path):
    """Before the fix the retrieval case crashed the worker hop (a 500) and
    the delivery case logged and delivered a string as a search result."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    Override(guardian, method, "modify", extra={
        "modifications": {"redactions": [{"path": path, "replacement": "gone"}]}})
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied, match="modify_not_applicable") as refused:
            run_turn(effects.storage)
    assert refused.value.method == method
    assert effects.writes == 0 and effects.memory_writes == 0


def test_r2_6_a_modify_replacing_a_replayed_step_is_refused(tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    with serve(guardian.core) as port:
        env(port)
        live = run_turn(effects.storage)
        Override(guardian, "steps/toolCallResult", "modify", extra={
            "modifications": {"redactions": [{"path": "/outputs/0/value"}]}})
        with pytest.raises(GuardDenied, match="modify_not_applicable"):
            guarded_replay(SESSION, TENANT, str(effects.storage),
                           str(live[0]["step_id"] - 1), USER)


# R2-7: an ended session_id under another tenant is a new session ---------
def test_r2_7_an_ended_session_id_in_another_tenant_reopens_nothing(tmp_path):
    """Pins the corrected `SessionTable.end` docstring (no code change)."""
    guardian = make_guardian(tmp_path / "guardian")
    channel, _, _ = opened(guardian)
    old_hook = channel._transport.sent[-1]  # its signed turnStart, tenant TENANT
    channel.step(classify("session.end"), payloads.session_end("completed", channel.head, 3))
    sealed = guardian.store.entries(GUARDIAN_TENANT, channel.session_id)
    other = session(guardian, tenant="tenant-other")
    other.session_id = channel.session_id  # only a key holder can sign this handshake
    other.handshake()
    assert guardian.store.session(GUARDIAN_TENANT, channel.session_id)["status"] == "sealed"
    assert guardian.store.entries(GUARDIAN_TENANT, channel.session_id) == sealed
    assert guardian.store.session("tenant-other", channel.session_id)["entry_count"] == 0
    reply = json.loads(guardian.core.handle(old_hook))
    assert reply["error"]["code"] == -32000  # session.tenant_mismatch
    assert guardian.store.entries("tenant-other", channel.session_id) == []


# R2-8: the persistence writes are decided before the session lock --------
def test_r2_8_the_writes_are_decided_before_the_session_lock(tmp_path, monkeypatch, guarded):
    """Before the fix every memoryStore write decision ran under the lock."""
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    held, decided = threading.local(), []
    real_lock, real_decide = query_pipeline._get_session_lock, guard_module.TurnGuard._decide

    class Watched:
        def __init__(self, lock):
            self.lock = lock

        def __enter__(self):
            held.inside = True
            return self.lock.__enter__()

        def __exit__(self, *exc):
            held.inside = False
            return self.lock.__exit__(*exc)

    def recording(guard, name, payload, **kwargs):
        decided.append((name, getattr(held, "inside", False)))
        return real_decide(guard, name, payload, **kwargs)
    monkeypatch.setattr(query_pipeline, "_get_session_lock",
                        lambda *args: Watched(real_lock(*args)))
    monkeypatch.setattr(guard_module.TurnGuard, "_decide", recording)
    with serve(guardian.core) as port:
        env(port)
        steps = run_turn(effects.storage)
    assert len(steps) == 2 and effects.writes == 4
    writes = [inside for name, inside in decided
              if name in ("trajectory.append", "records.append")]
    assert len(writes) == 4 and not any(writes)
    memory = [inside for name, inside in decided if name == "memory.write"]
    assert memory and all(memory)  # these need the logger's step_count: still locked


# R2-10: records are split in one pass by origin -------------------------
def test_r2_10_records_split_by_origin_in_order():
    def record(n, origin):
        return {"id": n, "metadata_json": json.dumps({"origin": origin})}
    found = [record(1, "user"), record(2, "agent"), record(3, "user"), record(4, "other")]

    class Engine:
        def extract_turn_records(self, turn):
            return found
    by_user, by_agent = query_memory.turn_record_groups(Engine(), SESSION, 0, "q", [])
    assert [r["id"] for r in by_user] == [1, 3]
    assert [r["id"] for r in by_agent] == [2, 4]
