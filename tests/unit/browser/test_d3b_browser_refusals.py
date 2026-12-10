# component: browser_test_suite
# role: d3b_browser_refusal_tests
# consumes: guardian/browser, guardian/shared/acs (signing),
#           guardian/shared/acs_client (channel: it shares the reply checks)
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only)

"""D-3b review fixes: the browser agent accepts a ServerHello only under every
check the real client makes, reports a step the envelope builder refuses or
an exchange that fails per step, and stops after a refusal as the client does.
A Guardian crash inside an exchange still raises (D-3c, R-51)."""

import itertools
import json
from types import SimpleNamespace

import pytest

from guardian.browser import build_browser_guardian, run_sequence, signer
from guardian.browser import sequence as browser_sequence
from guardian.shared.acs import reply_checks
from guardian.shared.acs.signing import sign_response
from guardian.shared.acs_client import channel
from tests.unit.browser.test_d3b_browser_mode import (
    DEMO,
    QUERY,
    SEND,
    ask,
    read,
    send,
    sequence,
    step,
)

STOPPED = ("not_sent", "stopped_after_refusal")


@pytest.fixture
def guardian(tmp_path):
    return build_browser_guardian(DEMO, store_dir=tmp_path / "store")


def outcomes(run) -> list:
    return [(r["method"], r["outcome"], r.get("refusal") or r.get("reason"))
            for r in run["results"]]


def test_the_client_and_the_browser_agent_call_one_copy_of_the_reply_checks():
    """R-51 (D-3c): the checks moved to reply_checks; neither side keeps its own."""
    for name in ("reply_problem", "chain_problem", "server_hello_problem", "HANDSHAKE"):
        assert getattr(channel, name) is getattr(reply_checks, name) is getattr(signer, name)
    assert channel.client_hello is reply_checks.client_hello
    for module in (channel, signer):
        assert not {"PROFILES", "FAIL_CLOSED_METHODS", "METHODS_IMPLEMENTED"} & set(vars(module))


def resigned_hello(guardian, change):
    """A wire that alters the ServerHello and signs it again with the session key,
    so only the acceptance checks, not the signature, can catch it."""
    def wire(body, handle):
        reply = json.loads(handle(body))
        request = json.loads(body)
        if request["method"] != "handshake/hello":
            return json.dumps(reply).encode("utf-8")
        result = {k: v for k, v in reply["result"].items() if k != "signature"}
        change(result["payload"])
        key_id, ikm = guardian.keyring.active()
        signed = sign_response({**reply, "result": result}, key_id=key_id, ikm=ikm,
                               session_id=request["params"]["metadata"]["session_id"])
        return json.dumps(signed).encode("utf-8")
    return wire


def drop_method(hello):
    hello["methods_evaluated"].remove(SEND)


def drop_profile(hello):
    hello["profiles_accepted"].remove("acs-audit")


@pytest.mark.parametrize("change, reason", [
    (drop_method, "methods_not_evaluated"),
    (drop_profile, "profiles_not_accepted"),
])
def test_a_signed_server_hello_the_client_would_refuse_is_refused(guardian, change, reason):
    run = run_sequence(guardian, sequence(ask()), exchange=resigned_hello(guardian, change))
    assert outcomes(run)[0] == ("handshake/hello", "refused", reason)
    assert all(r["outcome"] == "not_sent" for r in run["results"][1:])
    assert "steps/sessionEnd" not in [r["method"] for r in run["results"]]


def test_an_unaltered_resigned_hello_is_accepted(guardian):
    run = run_sequence(guardian, sequence(ask()),
                       exchange=resigned_hello(guardian, lambda hello: None))
    assert all(r["outcome"] == "decision" for r in run["results"])


def test_a_step_the_builder_refuses_is_reported_and_the_run_goes_on(guardian):
    bad = {**read(), "request_id": "read-1", "note": "not a UUID"}
    run = run_sequence(guardian, sequence(ask(), bad, send("me@example.com", QUERY)))
    assert outcomes(run)[5] == (SEND, "not_sent", "internal.build_invalid")
    assert run["results"][5]["note"] == "not a UUID" and "handle_s" not in run["results"][5]
    assert [r["outcome"] for r in run["results"][6:]] == ["decision", "decision"]
    assert run["results"][-1]["method"] == "steps/sessionEnd"


def test_an_exchange_that_raises_is_a_refusal_and_the_run_stops(guardian):
    def wire(body, handle):
        if json.loads(body)["method"] == "steps/userMessage":
            raise ConnectionError("dropped")
        return handle(body)

    run = run_sequence(guardian, sequence(ask(), send("me@example.com", QUERY)), exchange=wire)
    assert outcomes(run)[4:] == [("steps/userMessage", "refused", "exchange_failed"),
                                 (SEND, *STOPPED)]
    assert run["session_id"] and run["results"][3]["outcome"] == "decision"


def test_a_guardian_crash_raises_and_is_never_a_refusal(guardian, monkeypatch):
    def crash(body):
        raise RuntimeError("guardian bug")

    monkeypatch.setattr(guardian.core, "handle", crash)
    with pytest.raises(RuntimeError, match="guardian bug"):
        run_sequence(guardian, sequence(ask()))


def passes_it_on(body, handle):
    return handle(body)


def turns_it_into_a_transport_failure(body, handle):
    try:
        return handle(body)
    except RuntimeError:
        raise ConnectionError("dropped") from None


def swallows_it(body, handle):
    try:
        return handle(body)
    except RuntimeError:
        return b"{}"


@pytest.mark.parametrize("wire", [passes_it_on, turns_it_into_a_transport_failure, swallows_it])
def test_a_guardian_crash_inside_an_exchange_raises_and_is_never_a_refusal(
        guardian, monkeypatch, wire):
    def crash(body):
        raise RuntimeError("guardian bug")

    monkeypatch.setattr(guardian.core, "handle", crash)
    with pytest.raises(RuntimeError, match="guardian bug"):
        run_sequence(guardian, sequence(ask()), exchange=wire)


def test_handle_s_times_the_exchange_and_not_the_reply_check(guardian, monkeypatch):
    """D-3b timed signer.check too; TIMING_SCOPE puts checking outside the span."""
    real_check = signer.ScriptedAgent.check
    ticks = itertools.count()  # sequence.py's clock only: one tick per reading

    def slow_check(self, request, raw):
        for _ in range(100):  # the check's span, if timed, adds 100 ticks
            next(ticks)
        return real_check(self, request, raw)

    monkeypatch.setattr(signer.ScriptedAgent, "check", slow_check)
    monkeypatch.setattr(browser_sequence, "time",
                        SimpleNamespace(perf_counter=lambda: float(next(ticks))))
    run = run_sequence(guardian, sequence())
    assert [r["handle_s"] for r in run["results"]] == [1.0] * len(run["results"])


def test_after_a_tampered_reply_nothing_more_is_sent(guardian):
    sent = []

    def wire(body, handle):
        sent.append(json.loads(body)["method"])
        reply = json.loads(handle(body))
        if sent[-1] == "steps/userMessage":
            reply["result"]["decision"] = "deny"
        return json.dumps(reply).encode("utf-8")

    given = sequence(ask(), step("steps/turnEnd", {"turn_id": "turn-1", "reason": "completed"}))
    run = run_sequence(guardian, given, exchange=wire)
    assert outcomes(run)[4:] == [("steps/userMessage", "refused", "bad_signature"),
                                 ("steps/turnEnd", *STOPPED)]
    assert sent[-1] == "steps/userMessage" and "steps/sessionEnd" not in sent
