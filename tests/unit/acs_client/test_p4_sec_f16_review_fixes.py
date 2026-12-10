# component: p4_security_test_suite
# role: acs_f16_review_fix_tests
# consumes: guardian/shared/query_pipeline.py, guardian/shared/acs_client, guardian/acs_guardian,
#           guardian/query_api
# produces: pytest_results
# db_role: none (tmp storage and tmp Guardian stores only)

"""Regression tests for the F16 `/code-review high` of 2026-10-20, findings 1
to 9 (decomposition §I.20.12). Each fails on the code before its fix; the
ones about ordering prove the denial or refusal comes before the side
effect it must prevent (no Guardian session, no model call, no write)."""

import contextlib
import json
import sqlite3
from pathlib import Path

import pytest

from guardian.acs_guardian.bundle import BundleConfig
from guardian.acs_guardian.store import tenant_file_name
from guardian.shared import query_pipeline
from guardian.shared.acs_client import guard as guard_module
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.budget import TurnBudget
from guardian.shared.acs_client.classes import classify
from guardian.shared.acs_client.decisions import Decision, InvalidModifications, apply_modifications
from guardian.shared.acs_client.errors import GuardDenied, GuardUnavailable
from guardian.shared.atdp_logger import ATDPTrajectoryLogger
from guardian.shared.request_cancel import CancelToken, RequestCancelled
from guardian.shared.vram_scheduler import VramLockBusy
from tests.unit.acs_client import acs_support
from tests.unit.acs_client.acs_support import (
    InProcessTransport,
    Override,
    make_guardian,
    opened,
    serve,
    url,
)
from tests.unit.acs_client.test_p4_sec_f16_t09_t11_pipeline import (
    SESSION,
    TENANT,
    USER,
    WEIGHTS,
    Effects,
    _step_types,
    answer,
    run_turn,
)


def _statuses(guardian, tenant=TENANT) -> list:
    path = guardian.root / "store" / tenant_file_name(tenant)
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(path)) as connection:
        return [s for (s,) in connection.execute("SELECT status FROM sessions ORDER BY rowid")]


def _env(monkeypatch, guardian, port, tmp_path, **extra):
    monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(port))
    monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
    monkeypatch.setenv("GUARDIAN_ACS_AUDIT_DIR", str(tmp_path / "audit"))
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "guardian")
    return guardian, lambda port: _env(monkeypatch, guardian, port, tmp_path)


# Finding 1: abandoned sessions can't hold the Guardian's table ----------
def test_f1_a_full_table_reclaims_the_least_recently_active_idle_session(tmp_path):
    guardian = make_guardian(tmp_path, max_sessions=2)
    oldest, _, turn = opened(guardian)
    opened(guardian)
    for ctx, idle_s in zip(guardian.engine._contexts.values(), (120, 90), strict=True):
        ctx.last_seen -= idle_s  # both abandoned past reclaim_idle_s (60 s)
    opened(guardian)  # refused with session.capacity before the fix
    assert _statuses(guardian, acs_support.TENANT) == ["reclaimed", "open", "open"]
    with pytest.raises(GuardUnavailable, match="guardian_error_-32003"):
        oldest.step(classify("turn.end"), payloads.turn_end(turn, "completed", 0), turn_id=turn)


def test_f1_a_full_table_of_active_sessions_still_refuses_a_new_one(tmp_path):
    guardian = make_guardian(tmp_path, max_sessions=2)
    opened(guardian)
    opened(guardian)
    with pytest.raises(GuardUnavailable, match="startup_refused:guardian_error_-32000"):
        opened(guardian)
    assert _statuses(guardian, acs_support.TENANT) == ["open", "open"]


def test_f1_a_turn_cancelled_during_generation_releases_its_session(
        tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    cancel = CancelToken()

    def gone(worker, query, results):
        cancel.cancel()
        raise RequestCancelled("the client went away during generation")
    monkeypatch.setattr(query_pipeline, "ask_worker", gone)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(RequestCancelled):
            query_pipeline._run_pipeline_sync(
                "What is Paris?", TENANT, SESSION, str(effects.storage), user_id=USER,
                permitted_tools=["text_search", "summarize"], authenticated=True, cancel=cancel)
    assert _statuses(guardian) == ["sealed"] and effects.writes == 0
    assert _step_types(guardian)[0][-2:] == ["steps/turnEnd", "steps/sessionEnd"]


def test_f1_a_cancel_mid_exchange_closes_without_the_unknown_head(tmp_path, monkeypatch):
    """The Guardian chained userMessage, but its answer never arrived: the
    client can't vouch for the head, so the close-out sends none (a stale
    one would be CHAIN_MISMATCH and leave the session open)."""
    guardian = make_guardian(tmp_path)
    token = CancelToken()

    class CutAfterDelivery(InProcessTransport):
        def __init__(self, *args):
            super().__init__(guardian.core)

        def exchange(self, body, *, timeout_s, cancel=None):
            reply = super().exchange(body, timeout_s=timeout_s, cancel=cancel)
            if json.loads(body)["method"] == "steps/userMessage":
                token.cancel()
                raise RequestCancelled("the client went away mid-exchange")
            return reply
    monkeypatch.setattr(guard_module, "HttpTransport", CutAfterDelivery)
    monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
    with pytest.raises(RequestCancelled):
        with guard_module.guarded_turn(tenant_id="anonymous", user_id="anonymous",
                                       hera_session_id="s", authenticated=False,
                                       permitted_tools=["text_search"], worker=False,
                                       cancel=token) as turn:
            turn.user_message("q")
    assert _statuses(guardian, "anonymous") == ["sealed"]


# Finding 2: every ended turn ends its session ---------------------------
class _RecordingChannel:
    """A channel whose Guardian denies turnStart, and so (check_order) any
    turnEnd: that turn never opened."""
    agent_id, tenant_id = "hera-query-api", "t"
    hello = {"timeout_config": {"default_ms": 2_000}}
    head, head_known = None, True

    def __init__(self):
        self.sent, self.budget = [], TurnBudget(5_000, 2_000)

    def handshake(self):
        return self.hello

    def step(self, operation, payload, *, turn_id=None, closing=False):
        self.sent.append(operation.name)
        verdict = "deny" if operation.name in ("turn.start", "turn.end") else "allow"
        return Decision(verdict, f"r-{len(self.sent)}", "c" * 64)

    def note_refusal(self, *args):
        pass


def test_f2_a_refused_turn_start_still_ends_the_session():
    channel = _RecordingChannel()
    guard = guard_module.TurnGuard(channel, user_id="u", hera_session_id="s",
                                   authenticated=False, cancel=None)
    with pytest.raises(GuardDenied) as refused:
        guard._start(permitted_tools=["text_search"], worker=False, replay=False)
    guard.abort(refused.value)
    assert "turn.end" not in channel.sent and channel.sent[-1] == "session.end"


def test_f2_a_refused_turn_end_still_ends_the_session(tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    Override(guardian, "steps/turnEnd", "deny")
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied):
            run_turn(effects.storage)
    assert _statuses(guardian) == ["sealed"]


def test_f2_a_refused_turn_end_at_the_turns_exit_still_ends_the_session(
        tmp_path, monkeypatch, guarded):
    """The exit path a caller that doesn't finish itself relies on (the replay)."""
    guardian, env = guarded
    Override(guardian, "steps/turnEnd", "deny")
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied):
            with guard_module.guarded_turn(tenant_id="anonymous", user_id="anonymous",
                                           hera_session_id="s", authenticated=False,
                                           permitted_tools=["text_search"],
                                           worker=False) as turn:
                turn.user_message("q")
    assert _statuses(guardian, "anonymous") == ["sealed"]


# Finding 3: nothing fails a turn once it commits; a retry never duplicates
@pytest.mark.parametrize("verdict", ["deny", "error"])
@pytest.mark.parametrize("method", ["steps/turnEnd", "steps/sessionEnd"])
def test_f3_a_refusal_at_the_turns_end_writes_nothing_and_a_retry_logs_once(
        tmp_path, monkeypatch, guarded, method, verdict):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    Override(guardian, method, "deny", nth=1,
             raise_error=RuntimeError("synthetic") if verdict == "error" else None)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied if verdict == "deny" else GuardUnavailable):
            run_turn(effects.storage)
        assert effects.writes == 0 and effects.memory_writes == 0
        retried = run_turn(effects.storage)  # the client's retry
    logged = ATDPTrajectoryLogger(session_id=SESSION, tenant_id=TENANT,
                                  storage_dir=str(effects.storage))
    assert logged.step_count == len(retried) == 2


def test_f3_the_session_is_sealed_before_the_first_write(tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    at_first_write = []
    counted = ATDPTrajectoryLogger.log_step

    def log_step(logger, *args, **kwargs):
        at_first_write.append(_statuses(guardian))
        return counted(logger, *args, **kwargs)
    monkeypatch.setattr(ATDPTrajectoryLogger, "log_step", log_step)
    with serve(guardian.core) as port:
        env(port)
        run_turn(effects.storage)
    assert at_first_write[0] == ["sealed"]


def test_f3_a_deferral_that_spends_the_budget_fails_before_any_write(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "g", bundle=BundleConfig(
        defer_resolution_timeout_ms=60_000))
    effects = Effects(monkeypatch, tmp_path / "storage")
    with serve(guardian.core) as port:
        _env(monkeypatch, guardian, port, tmp_path, GUARDIAN_ACS_TURN_BUDGET_MS="1500")
        with pytest.raises(GuardUnavailable, match="budget_exhausted"):
            run_turn(effects.storage)  # the retrieved memory group's DEFER waits it out
    assert effects.writes == 0 and effects.memory_writes == 0


# Finding 4: only a turn that calls the worker asks the model host -------
def test_f4_a_turn_without_evidence_never_asks_the_model_host(tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")

    class NoHits:
        def text_search(self, query, top_k=5):
            return []

    def host_down(factory):
        raise VramLockBusy("the model host is unreachable")
    monkeypatch.setattr(query_pipeline, "_search_engine", NoHits())
    monkeypatch.setattr(guard_module, "resolve_worker", host_down)
    with serve(guardian.core) as port:
        env(port)
        steps = run_turn(effects.storage)
    assert len(steps) == 1 and effects.model_calls == 0
    assert "agbom/changed" not in _step_types(guardian)[0]


def test_f4_a_banned_worker_is_denied_after_retrieval_before_generation(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "g", bundle=BundleConfig(
        banned_model_digests=frozenset({WEIGHTS})))
    effects = Effects(monkeypatch, tmp_path / "storage")
    with serve(guardian.core) as port:
        _env(monkeypatch, guardian, port, tmp_path)
        with pytest.raises(GuardDenied):
            run_turn(effects.storage)
    assert effects.searches == 1 and effects.model_calls == 0 and effects.writes == 0
    assert _step_types(guardian)[0][-1] == "steps/sessionEnd"


# Finding 5: a capability violation is a 403 before the Guardian ---------
def test_f5_a_capability_violation_is_refused_before_the_guardian_is_asked(
        tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")

    def turn():
        query_pipeline._run_pipeline_sync("q", TENANT, SESSION, str(effects.storage),
                                          user_id=USER, permitted_tools=["summarize"],
                                          authenticated=True)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(PermissionError) as refused:
            turn()
    assert not isinstance(refused.value, GuardDenied)
    assert _statuses(guardian) == [] and not list((tmp_path / "audit").glob("*.jsonl"))
    monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(1))  # the Guardian down: still the 403
    with pytest.raises(PermissionError):
        turn()
    assert effects.searches == 0 and effects.writes == 0


# Finding 6: turnEnd's step_count is the turn's own entries --------------
def test_f6_turn_end_counts_the_entries_between_turn_start_and_turn_end(
        tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    sent = {}
    handler = guardian.core._hook_handler

    def recording(accepted):
        request = accepted.request.validated
        if request["method"] == "steps/turnEnd":
            sent["step_count"] = request["params"]["payload"]["step_count"]
        return handler(accepted)
    guardian.core._hook_handler = recording
    with serve(guardian.core) as port:
        env(port)
        run_turn(effects.storage)
    types = _step_types(guardian)[0]
    assert sent["step_count"] == types.index("steps/turnEnd") - types.index("steps/turnStart") - 1


# Finding 7: no MODIFY may replace a Provenance object -------------------
_PROVENANCE = {"provenance_id": "pv-1", "origin": "retrieved"}
_KNOWLEDGE = {"query": {"value": "q", "provenance": _PROVENANCE},
              "results": [{"value": {"title": "t", "snippet": "s"}, "provenance": _PROVENANCE}]}


@pytest.mark.parametrize("path", ["/results/0", "/results", "/query"])
def test_f7_a_redaction_over_a_provenance_object_is_refused(path):
    with pytest.raises(InvalidModifications, match="holds provenance"):
        apply_modifications({"redactions": [{"path": path}]}, _KNOWLEDGE,
                            method="steps/knowledgeRetrieval")
    leaf = apply_modifications({"redactions": [{"path": "/results/0/value/snippet"}]},
                               _KNOWLEDGE, method="steps/knowledgeRetrieval")
    assert leaf["results"][0]["value"]["snippet"] == "[REDACTED]"


def test_f7_such_a_modify_is_a_denial_before_the_model_or_any_write(
        tmp_path, monkeypatch, guarded):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    Override(guardian, "steps/knowledgeRetrieval", "modify", extra={
        "modifications": {"redactions": [{"path": "/results/0"}]}})
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied, match="invalid_modifications"):  # a TypeError before
            run_turn(effects.storage)
    assert effects.model_calls == 0 and effects.writes == 0


# Finding 8: the route's Guardian bodies name no internal reason ---------
def test_f8_guardian_outcomes_answer_a_fixed_body_and_log_the_reason(
        tmp_path, monkeypatch, guarded, caplog):
    from fastapi.testclient import TestClient

    from guardian.query_api.service import app
    guardian, env = guarded
    Override(guardian, "steps/userMessage", "modify", extra={
        "modifications": {"modified_content": "replacement"}})
    client = TestClient(app)
    body = {"query": "synthetic", "tenant_id": "t-route"}
    with serve(guardian.core) as port:
        env(port)
        denied = client.post("/query/stream", json=body, headers={"x-client-id": "f16-r8a"})
    monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(1))
    down = client.post("/query/stream", json=body, headers={"x-client-id": "f16-r8b"})
    assert (denied.status_code, denied.json()["detail"]) == (403, "denied by the ACS Guardian")
    assert (down.status_code, down.json()["detail"]) == (503, "no usable ACS Guardian decision")
    assert "invalid_modifications" in caplog.text and "startup_refused" in caplog.text


# Finding 9: both records name the query that ran ------------------------
@pytest.mark.parametrize("nth, hop", [(2, 0), (3, 1)])  # the search's request, the model's
def test_f9_the_trajectory_and_the_proxy_record_name_the_query_that_ran(
        tmp_path, monkeypatch, guarded, nth, hop):
    guardian, env = guarded
    effects = Effects(monkeypatch, tmp_path / "storage")
    asked = []

    def ask(worker, query, results):
        asked.append(query)
        return answer()
    monkeypatch.setattr(query_pipeline, "ask_worker", ask)
    Override(guardian, "steps/toolCallRequest", "modify", nth=nth, extra={
        "modifications": {"parameter_overrides": {"query": "overridden query"}}})
    with serve(guardian.core) as port:
        env(port)
        steps = run_turn(effects.storage, query="What is Paris?")
    assert steps[hop]["action"]["args"]["query"] == "overridden query"
    path = next(Path(effects.storage, "memory").rglob(f"trajectory_{SESSION}.jsonl"))
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if hop == 0:
        assert "overridden query" in records[0]["action_payload_json"]
        assert "Paris" not in records[0]["action_payload_json"]
    else:
        assert asked == ["overridden query"]
        assert steps[0]["action"]["args"]["query"] == "What is Paris?"
