# component: p4_security_test_suite
# role: acs_t03_code_review_regressions
# consumes: guardian/acs_guardian, guardian/shared/acs (builders, errors)
# produces: pytest_results
# db_role: none

"""F16-T03: regressions for the /code-review high of 2026-10-17
(decomposition §I.19.7). Fixed with the user's triage: 2 (handler error
replies normalised), 3 (a configurable session cap, no eviction), 4 (handle()
never raises), 5 (a mid-session version mismatch is -32602), 6 (a proposed
24-hour skew ceiling), 7 (a failing ping keeps its id), 8 (error data chosen
by code), 9 (one ACS_VERSION), 10 (one admission step). Declined: 1, kept as
a behaviour guard below."""

import json
from datetime import datetime

import pytest

from guardian.acs_guardian import config as config_module
from guardian.acs_guardian import core as core_module
from guardian.acs_guardian import handshake
from guardian.acs_guardian.config import DEFAULT_MAX_SESSIONS, MAX_SKEW_WINDOW_MS, GuardianConfig
from guardian.acs_guardian.sessions import Session, SessionTable
from guardian.shared.acs import builders, errors
from guardian.shared.acs.builders import build_response
from guardian.shared.acs.errors import AcsError
from tests.unit.acs_guardian.conftest import (
    SESSION,
    SESSION_2,
    client_hello,
    code,
    established,
    guardian,
    hello_request,
    raw,
    request,
    send,
)


def _allow(accepted):
    validated = accepted.request.validated
    return build_response(envelope_id=validated["id"],
                          request_id=validated["params"]["request_id"], decision="allow")


def _error(error: dict, **top):
    return lambda accepted: {"jsonrpc": "2.0", "id": accepted.request.validated["id"],
                             "error": error, **top}


# Finding 1 (declined): a declared method the Guardian doesn't evaluate is admitted.

def test_a_declared_but_not_evaluated_method_is_admitted():
    # handshake.json:80: "Clients MAY still emit them for audit but MUST treat
    # them as ALLOW-by-default", so -32003 would refuse a permitted message.
    seen = []
    core = guardian(handler=lambda accepted: seen.append(accepted) or _allow(accepted))
    methods = ["steps/userMessage", "steps/turnStart"]
    hello = send(core, hello_request(hello=client_hello(methods_implemented=methods)))
    assert hello["result"]["payload"]["methods_evaluated"] == ["steps/userMessage"]
    assert "result" in send(core, request("steps/turnStart"))
    assert seen[0].session.methods_evaluated == ("steps/userMessage",)


# Finding 2: a handler's error reply is rebuilt from a registered code, or refused.

@pytest.mark.parametrize("handler", [
    _error({"code": -32004, "message": "policy db timeout at 10.0.0.5"}),
    _error({"code": -32000, "message": "SESSION_REFUSED", "data": {"trace": "x"}}),
    _error({"code": -32000, "message": "SESSION_REFUSED"}, debug={"x": 1}),
    _error({"code": -32099, "message": "Custom"}),
    _error({"code": -32000.0, "message": "SESSION_REFUSED"}),
    lambda accepted: {"jsonrpc": "2.0", "id": None,
                      "error": {"code": -32000, "message": "SESSION_REFUSED"}},
], ids=["internal-text", "data", "unknown-member", "unregistered-code", "float-code",
        "null-id"])
def test_a_non_registered_handler_error_is_internal(handler):
    reply = send(established(handler=handler), request())
    assert reply == {"jsonrpc": "2.0", "id": 1,
                     "error": {"code": -32603, "message": "Internal error"}}


def test_a_registered_handler_error_is_passed_rebuilt():
    core = established(handler=_error({"code": -32007, "message": "Internal error"}))
    assert code(send(core, request())) == -32603  # -32007 isn't registered yet (T04)
    core = established(handler=_error({"code": -32000, "message": "SESSION_REFUSED"}))
    assert send(core, request()) == {"jsonrpc": "2.0", "id": 1,
                                     "error": {"code": -32000, "message": "SESSION_REFUSED"}}


# Finding 3: a configurable session cap; refusal at capacity; no eviction.

def test_a_full_session_table_refuses_new_sessions_and_keeps_old_ones():
    core = guardian(handler=_allow, max_sessions=1)
    assert "result" in send(core, hello_request())
    reply = send(core, hello_request(session=SESSION_2, key_id="k2"))
    assert reply["error"] == {"code": -32000, "message": "SESSION_REFUSED"}
    assert "result" in send(core, request())  # the first session still works
    assert code(send(core, request(session=SESSION_2, key_id="k2"))) == -32003


def test_the_session_cap_default_is_documented_and_validated():
    assert DEFAULT_MAX_SESSIONS == 100
    assert "100" in config_module.__doc__ and "1.2 GB" in config_module.__doc__
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            GuardianConfig(policy_requires_provenance=False, methods_evaluated=frozenset(),
                           timeout_default_ms=1, max_sessions=bad)


# Finding 4: handle() never raises.

def test_an_encoding_failure_becomes_an_internal_error_with_the_id(monkeypatch):
    real = core_module.to_wire
    calls = []

    def flaky(reply):
        calls.append(reply)
        if len(calls) == 1:
            raise AcsError("canon.lib_value_error")
        return real(reply)

    core = established(handler=_allow)
    monkeypatch.setattr(core_module, "to_wire", flaky)
    reply = json.loads(core.handle(raw(request())))
    assert reply == {"jsonrpc": "2.0", "id": 1,
                     "error": {"code": -32603, "message": "Internal error"}}


@pytest.mark.parametrize("data", [b"{", raw(request())], ids=["parse-error", "request"])
def test_a_failing_error_builder_falls_back_to_fixed_bytes(monkeypatch, data):
    def broken(*args, **kwargs):
        raise RuntimeError("builder broke")

    core = guardian()
    monkeypatch.setattr(core_module, "error_reply", broken)
    assert core.handle(data) == core_module.LAST_RESORT
    assert json.loads(core_module.LAST_RESORT) == {
        "jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": "Internal error"}}


# Finding 5: a mid-session acs_version mismatch is -32602, with no data.

def test_a_hook_version_mismatch_is_invalid_params_and_the_session_survives():
    core = established(handler=_allow)
    envelope = request(change=lambda e: e["params"].update(acs_version="0.1.1"))
    assert send(core, envelope)["error"] == {"code": -32602, "message": "Invalid params"}
    assert "result" in send(core, request())


# Finding 6: the proposed 24-hour skew ceiling.

@pytest.mark.parametrize("value,accepted", [
    (0, True), (MAX_SKEW_WINDOW_MS, True), (MAX_SKEW_WINDOW_MS + 1, False), (10**20, False),
])
def test_skew_window_ceiling(value, accepted):
    arguments = {"policy_requires_provenance": False, "methods_evaluated": frozenset(),
                 "timeout_default_ms": 1, "skew_window_ms": value}
    if accepted:
        assert GuardianConfig(**arguments).skew_window_ms == value
    else:
        with pytest.raises(ValueError):
            GuardianConfig(**arguments)
    assert MAX_SKEW_WINDOW_MS == 86_400_000


# Finding 7: a ping that fails on the Guardian's side keeps its id.

def test_a_ping_with_a_naive_clock_answers_with_its_id():
    core = guardian(clock=lambda: datetime(2026, 10, 17, 12, 0, 0))
    envelope = request("system/ping", payload={}, signed=False, envelope_id="probe-7")
    reply = send(core, envelope)
    assert reply == {"jsonrpc": "2.0", "id": "probe-7",
                     "error": {"code": -32603, "message": "Internal error"}}


# Finding 8: error data is chosen by wire code, not by reason prefix.

def test_error_data_follows_the_code(monkeypatch):
    monkeypatch.setattr(errors, "_PREFIX_CODES",
                        errors._PREFIX_CODES + (("negotiation.", errors.UNSUPPORTED_VERSION),))
    core = guardian()
    assert core._data("negotiation.other") == {"supported_versions": ["0.1.0"]}
    assert core._data("skew.out_of_window") == {"skew_window_ms": 300_000}
    assert core._data("params.acs_version_mismatch") is None


# Finding 9: one ACS_VERSION constant.

def test_one_acs_version_constant():
    assert handshake.ACS_VERSION is builders.ACS_VERSION
    assert not hasattr(config_module, "ACS_VERSION")


# Finding 10: one admission step under one lock.

def test_admit_is_one_step_that_returns_the_session():
    table = SessionTable(max_requests_per_session=10, max_sessions=10)
    session = Session(SESSION, "0.1.0", frozenset({"steps/userMessage"}), ())
    table.establish(session, "r0")
    assert table.admit(SESSION, "r1", method="steps/userMessage", acs_version="0.1.0") is session
    for kwargs, reason in [
        ({"session_id": SESSION_2}, "capability.no_session"),
        ({"method": "steps/agentResponse"}, "capability.not_negotiated"),
        ({"acs_version": "0.1.1"}, "params.acs_version_mismatch"),
        ({"request_id": "r1"}, "replay.duplicate_request_id"),
    ]:
        arguments = {"session_id": SESSION, "request_id": "r2", "method": "steps/userMessage",
                     "acs_version": "0.1.0", **kwargs}
        with pytest.raises(AcsError) as caught:
            table.admit(arguments.pop("session_id"), arguments.pop("request_id"), **arguments)
        assert caught.value.reason == reason
    assert not hasattr(table, "get") and not hasattr(table, "record")
