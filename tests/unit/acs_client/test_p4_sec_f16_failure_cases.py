# component: p4_security_test_suite
# role: acs_f16_failure_case_tests
# consumes: guardian/shared/acs_client, guardian/acs_guardian, guardian/shared/query_pipeline.py
# produces: pytest_results
# db_role: none (tmp storage only)

"""The 14 failure cases of Test Schema §4 (decomposition §C.2), each with the
semantics the schema requires and the Control Matrix §3 postures (startup
`refuse`, `on_decision_failure: deny`): no protected work runs, nothing is
written, and the outcome is recorded. FC7 per operation class is in
test_p4_sec_f16_t09_t11_pipeline.py; this module names one test per case,
fcNN, plus its variants."""

import json
import os
import threading
import time

import pytest

from guardian.shared import query_pipeline
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.audit import AuditLog
from guardian.shared.acs_client.budget import TurnBudget
from guardian.shared.acs_client.classes import classify
from guardian.shared.acs_client.decisions import Decision, apply_decision
from guardian.shared.acs_client.errors import GuardDenied, GuardUnavailable
from guardian.shared.acs_client.transport import HttpTransport
from guardian.shared.anonymous_session import new_anonymous_session_id
from guardian.shared.request_cancel import CancelToken, RequestCancelled
from tests.unit.acs_client.acs_support import (
    InProcessTransport,
    Override,
    black_hole,
    drip,
    free_port,
    make_guardian,
    opened,
    responder,
    serve,
    session,
    url,
)

PATH = "/acs/v0.1"
# A refused connect: immediate on Linux, about 2 s of retries on native Windows.
REFUSED = ("transport_failure", "decision_timeout")


class Spy:
    def __init__(self):
        self.calls = 0

    def text_search(self, query, top_k=5):
        self.calls += 1
        return [{"title": "synthetic", "snippet": "synthetic evidence"}]


@pytest.fixture
def turn(tmp_path, monkeypatch):
    """Runs one anonymous turn against the Guardian URL given; returns the
    outcome, the search spy and whether anything was written."""
    spy = Spy()
    monkeypatch.setattr(query_pipeline, "_search_engine", spy)
    storage = tmp_path / "storage"

    def run(guardian_url, keyring, **env):
        monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", guardian_url)
        monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(keyring))
        monkeypatch.setenv("GUARDIAN_ACS_AUDIT_DIR", str(tmp_path / "audit"))
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        try:
            outcome = query_pipeline._run_pipeline_sync(
                "synthetic question", "anonymous", new_anonymous_session_id(), str(storage))
        except Exception as exc:  # the test asserts which
            outcome = exc
        written = [p for p in storage.rglob("*") if p.is_file()] if storage.exists() else []
        return outcome, spy.calls, written
    return run


def _step_after_handshake(guardian, transport_after, **kwargs):
    channel, factory, turn_id = opened(guardian, **kwargs)
    channel._transport = transport_after
    return channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                        turn_id=turn_id)


# FC1 ------------------------------------------------------------------
def test_fc01_guardian_unreachable_at_startup_runs_nothing(tmp_path, turn):
    keyring = make_guardian(tmp_path / "g").keyring_path
    outcome, searches, written = turn(url(free_port()), keyring)
    assert isinstance(outcome, GuardUnavailable) and outcome.reason.startswith("startup_refused")
    assert searches == 0 and written == []


# FC2 ------------------------------------------------------------------
def test_fc02_handshake_refusal_or_version_mismatch_runs_nothing(tmp_path, turn):
    keyring = make_guardian(tmp_path / "g").keyring_path
    refusal = b'{"error":{"code":-32001,"message":"UNSUPPORTED_VERSION"},"id":1,"jsonrpc":"2.0"}'
    with responder(refusal) as port:
        outcome, searches, written = turn(url(port), keyring)
    assert isinstance(outcome, GuardUnavailable)
    assert outcome.reason == "startup_refused:guardian_error_-32001"
    assert searches == 0 and written == []


# FC3 ------------------------------------------------------------------
def test_fc03_a_silent_guardian_is_a_bounded_denial(tmp_path):
    guardian = make_guardian(tmp_path)
    with black_hole() as port:
        started = time.monotonic()
        with pytest.raises(GuardUnavailable, match="decision_timeout"):
            _step_after_handshake(guardian, HttpTransport(port, PATH), request_ms=300)
    assert time.monotonic() - started < 3


def test_fc03_a_slow_drip_answer_hits_the_total_deadline(tmp_path):
    guardian = make_guardian(tmp_path)
    with drip(b'{"jsonrpc":"2.0","id":1,"result":{}}', interval=0.1) as port:
        started = time.monotonic()
        with pytest.raises(GuardUnavailable, match="decision_timeout"):
            _step_after_handshake(guardian, HttpTransport(port, PATH), request_ms=400)
    assert time.monotonic() - started < 3


def test_fc03_the_turn_budget_is_cumulative(tmp_path):
    guardian = make_guardian(tmp_path)

    class Slow(InProcessTransport):  # every answer takes 20 ms
        def exchange(self, body, **kwargs):
            time.sleep(0.02)
            return super().exchange(body, **kwargs)
    with pytest.raises(GuardUnavailable, match="budget_exhausted"):  # 30 ms: two answers
        opened(guardian, budget_ms=30, transport=Slow(guardian.core))
    budget = TurnBudget(1000, 400)
    assert budget.request_timeout_s(2000) == pytest.approx(0.4)
    budget.consume(0.9)
    assert budget.request_timeout_s(2000) == pytest.approx(0.1, abs=1e-6)


def test_fc03_a_silent_guardian_at_startup_stops_the_turn_in_time(tmp_path, turn):
    keyring = make_guardian(tmp_path / "g").keyring_path
    with black_hole() as port:
        started = time.monotonic()
        outcome, searches, written = turn(url(port), keyring,
                                          GUARDIAN_ACS_REQUEST_TIMEOUT_MS="300")
    assert isinstance(outcome, GuardUnavailable) and searches == 0 and written == []
    assert time.monotonic() - started < 3


def test_fc03_a_failed_handshake_sends_nothing_more(tmp_path, monkeypatch):
    """No session exists and the Guardian gave no usable answer: the turn's
    best-effort close-out must not wait out another timeout on it."""
    from guardian.shared.acs_client import guard as guard_module
    from guardian.shared.acs_client.transport import TransportTimeout
    calls = []

    class Silent:
        def __init__(self, *args):
            pass

        def exchange(self, body, **kwargs):
            calls.append(json.loads(body)["method"])
            raise TransportTimeout("decision_timeout")
    monkeypatch.setattr(guard_module, "HttpTransport", Silent)
    monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(make_guardian(tmp_path).keyring_path))
    with pytest.raises(GuardUnavailable, match="startup_refused:decision_timeout"):
        with guard_module.guarded_turn(tenant_id="t", user_id="anonymous",
                                       hera_session_id="s", authenticated=False,
                                       permitted_tools=["text_search"], worker=False):
            pass
    assert calls == ["handshake/hello"]


def test_fc03_after_a_mid_turn_decision_failure_nothing_more_is_sent(tmp_path, monkeypatch):
    """The Guardian stops answering mid-turn: the step fails closed, and the
    turn's close-out sends nothing more (the session idles out on the Guardian)."""
    from guardian.shared.acs_client import guard as guard_module
    from guardian.shared.acs_client.transport import TransportTimeout
    guardian = make_guardian(tmp_path)
    sent = []

    class Failing(InProcessTransport):
        def __init__(self, *args):
            super().__init__(guardian.core)

        def exchange(self, body, **kwargs):
            sent.append(json.loads(body)["method"])
            if sent[-1] == "steps/userMessage" or len(sent) > 5:
                raise TransportTimeout("decision_timeout")
            return super().exchange(body, **kwargs)
    monkeypatch.setattr(guard_module, "HttpTransport", Failing)
    monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
    with pytest.raises(GuardUnavailable, match="decision_timeout"):
        with guard_module.guarded_turn(tenant_id="anonymous", user_id="anonymous",
                                       hera_session_id="s", authenticated=False,
                                       permitted_tools=["text_search"], worker=False) as turn:
            turn.user_message("q")
    assert sent[-1] == "steps/userMessage" and len(sent) == 5


# FC4 ------------------------------------------------------------------
def test_fc04_a_transport_failure_denies(tmp_path):
    """A refused connection. Linux refuses at once (transport_failure); native
    Windows retries a refused loopback connect for about 2 s, so there it
    surfaces as decision_timeout, still within the request's timeout."""
    guardian = make_guardian(tmp_path)
    started = time.monotonic()
    with pytest.raises(GuardUnavailable) as caught:
        _step_after_handshake(guardian, HttpTransport(free_port(), PATH), request_ms=3_000)
    assert caught.value.reason in REFUSED
    assert time.monotonic() - started < 4


# FC5 ------------------------------------------------------------------
@pytest.mark.parametrize("body, status, content_type", [
    (b"not json at all", 200, "application/json"),
    (b'{"jsonrpc":"2.0","id":1,"result":{"type":"final"}}', 200, "application/json"),
    (b'{"jsonrpc":"2.0","id":1,"result":{}}', 200, "text/plain"),
    (b"{}", 500, "application/json"),
])
def test_fc05_a_malformed_response_denies(tmp_path, body, status, content_type):
    guardian = make_guardian(tmp_path)
    with responder(body, status=status, content_type=content_type) as port:
        with pytest.raises(GuardUnavailable):
            _step_after_handshake(guardian, HttpTransport(port, PATH))


@pytest.mark.parametrize("modifications", [
    {"modified_content": "replacement"},
    {"redactions": [{"path": "/turn_id"}, {"path": "/turn_id"}]},
    {"redactions": [{"path": "/content/0/provenance/origin", "replacement": "system"}]},
    {"redactions": [{"path": "/nowhere"}]},
    {"parameter_overrides": {"query": "x"}},
])
def test_fc05_invalid_or_unappliable_modifications_are_a_deny(tmp_path, modifications):
    guardian = make_guardian(tmp_path)
    channel, factory, turn_id = opened(guardian)
    Override(guardian, "steps/userMessage", "modify", extra={"modifications": modifications})
    payload = payloads.user_message("q", factory.new("user_input", "hera:query"))
    decision = channel.step(classify("user.message"), payload, turn_id=turn_id)
    assert decision.decision == "modify"
    with pytest.raises(GuardDenied, match="invalid_modifications"):
        apply_decision(decision, payload, method="steps/userMessage", budget=TurnBudget(1, 1),
                       cancel=None)


# FC6 ------------------------------------------------------------------
def test_fc06_an_error_instead_of_a_decision_denies(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn_id = opened(guardian)
    Override(guardian, "steps/turnEnd", "deny", raise_error=RuntimeError("engine fault"))
    with pytest.raises(GuardUnavailable, match="guardian_error_-32603"):
        channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                     turn_id=turn_id)


def test_fc06_a_decision_missing_its_required_fields_denies(tmp_path):
    body = (b'{"jsonrpc":"2.0","id":5,"result":{"type":"final","acs_version":"0.1.0",'
            b'"request_id":"11111111-2222-4333-8444-555555555555","decision":"deny"}}')
    with responder(body) as port:
        with pytest.raises(GuardUnavailable):
            _step_after_handshake(make_guardian(tmp_path), HttpTransport(port, PATH))


# FC7 ------------------------------------------------------------------
def test_fc07_an_explicit_deny_blocks_the_turn_with_no_side_effect(tmp_path, turn):
    guardian = make_guardian(tmp_path / "g")
    Override(guardian, "steps/toolCallRequest", "deny")
    with serve(guardian.core) as port:
        outcome, searches, written = turn(url(port), guardian.keyring_path)
    assert isinstance(outcome, GuardDenied) and outcome.reason == "denied"
    assert searches == 0 and written == []


# FC8 ------------------------------------------------------------------
def test_fc08_a_replayed_request_is_refused_by_the_guardian(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn_id = opened(guardian)
    last = channel._transport.sent[-1]
    reply = json.loads(guardian.core.handle(last))
    assert reply["error"]["code"] == -32005


def test_fc08_a_replayed_response_is_refused_by_the_client(tmp_path):
    guardian = make_guardian(tmp_path)

    class Replaying(InProcessTransport):
        def exchange(self, body, *, timeout_s, cancel=None):
            reply = super().exchange(body, timeout_s=timeout_s, cancel=cancel)
            method = json.loads(body)["method"]
            if method == "steps/turnStart":
                self.kept = reply
            return self.kept if method == "steps/turnEnd" else reply
    channel, factory, turn_id = opened(guardian, transport=Replaying(guardian.core))
    with pytest.raises(GuardUnavailable, match="response_mismatch"):
        channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                     turn_id=turn_id)


# FC9 ------------------------------------------------------------------
def test_fc09_a_tampered_request_is_signature_invalid(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn_id = opened(guardian)
    tampered = json.loads(channel._transport.sent[-1])
    tampered["params"]["payload"]["turn_id"] = "turn-forged"
    tampered["params"]["request_id"] = "22222222-3333-4444-8555-666666666666"
    assert json.loads(guardian.core.handle(json.dumps(tampered).encode()))["error"]["code"] \
        == -32004


def test_fc09_a_response_signed_with_another_key_is_refused(tmp_path):
    from guardian.shared.acs.signing import sign_response
    guardian = make_guardian(tmp_path)

    class Forging(InProcessTransport):
        def exchange(self, body, *, timeout_s, cancel=None):
            reply = json.loads(super().exchange(body, timeout_s=timeout_s, cancel=cancel))
            if json.loads(body)["method"] == "steps/turnEnd" and "result" in reply:
                params = json.loads(body)["params"]
                result = {k: v for k, v in reply["result"].items() if k != "signature"}
                reply = sign_response({**reply, "result": result},
                                      session_id=params["metadata"]["session_id"],
                                      key_id=params["signature"]["key_id"],
                                      ikm=bytes(range(32)))  # not the session's key
            return json.dumps(reply).encode()
    channel, factory, turn_id = opened(guardian, transport=Forging(guardian.core))
    with pytest.raises(GuardUnavailable, match="bad_signature"):
        channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                     turn_id=turn_id)


# FC10 -----------------------------------------------------------------
def test_fc10_a_stale_timestamp_is_refused(tmp_path):
    from datetime import datetime, timedelta, timezone
    skew = {"offset": timedelta(0)}
    guardian = make_guardian(tmp_path, clock=lambda: datetime.now(timezone.utc) + skew["offset"])
    channel, factory, turn_id = opened(guardian)
    skew["offset"] = timedelta(minutes=10)
    with pytest.raises(GuardUnavailable, match="guardian_error_-32006"):
        channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                     turn_id=turn_id)
    with pytest.raises(GuardUnavailable, match="startup_refused:guardian_error_-32006"):
        session(guardian).handshake()


# FC11 -----------------------------------------------------------------
def test_fc11_a_failed_ping_is_not_an_enforcement_event(tmp_path):
    guardian = make_guardian(tmp_path)

    class NoPing(InProcessTransport):
        def exchange(self, body, *, timeout_s, cancel=None):
            if json.loads(body)["method"] == "system/ping":
                raise OSError("ping path down")
            return super().exchange(body, timeout_s=timeout_s, cancel=cancel)
    channel, factory, turn_id = opened(guardian, transport=NoPing(guardian.core))
    assert channel.ping() is False
    assert channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                        turn_id=turn_id).decision == "allow"


def test_fc11_a_good_ping_is_not_evidence_of_enforcement(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn_id = opened(guardian)
    Override(guardian, "steps/turnEnd", "deny", raise_error=RuntimeError("enforcement down"))
    assert channel.ping() is True
    with pytest.raises(GuardUnavailable):
        channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                     turn_id=turn_id)


# FC12 -----------------------------------------------------------------
def test_fc12_an_audit_sink_failure_never_changes_a_decision(tmp_path):
    guardian = make_guardian(tmp_path)
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("a file where the audit directory should be")
    audit = AuditLog(blocked)
    channel, factory, turn_id = opened(guardian, audit=audit)
    assert audit.failures > 0  # the evidence is missing, and that is recorded
    query = factory.new("user_input", "hera:query")
    assert channel.step(classify("user.message"), payloads.user_message("q", query),
                        turn_id=turn_id).decision == "allow"
    forged = factory.new("retrieved", "hera:query")
    assert channel.step(classify("user.message"), payloads.user_message("q", forged),
                        turn_id=turn_id).decision == "deny"


# FC13 -----------------------------------------------------------------
def test_fc13_a_trace_sink_failure_never_changes_a_decision(tmp_path):
    from guardian.acs_guardian.trace import TraceSink
    guardian = make_guardian(tmp_path)
    sink_dir = tmp_path / "trace-is-a-directory"
    sink_dir.mkdir()
    guardian.engine._trace = TraceSink(sink_dir)
    channel, factory, turn_id = opened(guardian)
    forged = factory.new("retrieved", "hera:query")
    assert channel.step(classify("user.message"), payloads.user_message("q", forged),
                        turn_id=turn_id).decision == "deny"
    guardian.engine._trace.flush()
    stats = guardian.engine._trace.stats()
    assert stats["failed"] > 0 and stats["emitted"] == 0


# FC14 -----------------------------------------------------------------
def test_fc14_cancelling_during_a_pending_decision_stops_it(tmp_path):
    guardian = make_guardian(tmp_path)
    cancel = CancelToken()
    channel, factory, turn_id = opened(guardian, cancel=cancel, request_ms=5_000)
    with black_hole() as port:
        channel._transport = HttpTransport(port, PATH)
        threading.Timer(0.2, cancel.cancel).start()
        started = time.monotonic()
        with pytest.raises(RequestCancelled):
            channel.step(classify("turn.end"), payloads.turn_end(turn_id, "completed", 1),
                         turn_id=turn_id)
    # POSIX (the WSL2 placement): the shut socket wakes the blocked read at once.
    # Native Windows doesn't wake a blocked recv on shutdown; the request's own
    # timeout (2 s, the ServerHello's default_ms) bounds it there.
    assert time.monotonic() - started < (1 if os.name == "posix" else 3)


def test_fc14_cancelling_a_deferred_decision_stops_the_wait(tmp_path):
    cancel = CancelToken()
    decision = Decision("defer", "r", "c", defer_details={
        "reason": "pending_dependency", "resolution_method": "timeout",
        "resolution_timeout_ms": 5_000, "timeout_decision": "deny"})
    threading.Timer(0.2, cancel.cancel).start()
    started = time.monotonic()
    with pytest.raises(RequestCancelled):
        apply_decision(decision, {}, method="steps/memoryStore",
                       budget=TurnBudget(10_000, 5_000), cancel=cancel)
    assert time.monotonic() - started < 2


def test_fc14_a_cancelled_turn_logs_nothing(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "g")
    cancel = CancelToken()

    class CancelOnSearch(Spy):
        def text_search(self, query, top_k=5):
            cancel.cancel()
            return super().text_search(query, top_k)
    monkeypatch.setattr(query_pipeline, "_search_engine", CancelOnSearch())
    with serve(guardian.core) as port:
        monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(port))
        monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
        storage = tmp_path / "storage"
        with pytest.raises(RequestCancelled):
            query_pipeline._run_pipeline_sync("q", "anonymous", new_anonymous_session_id(),
                                              str(storage), cancel=cancel)
    assert not storage.exists() or not any(p.is_file() for p in storage.rglob("*"))
