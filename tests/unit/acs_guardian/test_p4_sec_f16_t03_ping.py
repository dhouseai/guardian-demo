# component: p4_security_test_suite
# role: acs_t03_system_ping_tests
# consumes: guardian/acs_guardian, guardian/shared/acs (envelope)
# produces: pytest_results
# db_role: none

"""F16-T03: system/ping (C-45; FC11 server side; spec.md:354-371, 428).
Always allow, unsigned, regardless of policy, signature or session state;
never an ACS-specific code; no state change. Ping keeps answering when
normal request authentication would fail."""

import json

import pytest

from guardian.shared.acs.envelope import check_envelope
from tests.unit.acs_guardian.conftest import (
    SESSION,
    code,
    established,
    guardian,
    offset,
    raw,
    request,
    send,
)

UNKNOWN_SESSION = "99999999-9999-4999-8999-999999999999"


def _ping(**kwargs) -> dict:
    kwargs.setdefault("payload", {})
    kwargs.setdefault("signed", False)
    return request("system/ping", **kwargs)


def _assert_allow(reply: dict, envelope: dict) -> None:
    check_envelope(reply, "response")
    result = reply["result"]
    assert reply["id"] == envelope["id"]
    assert result["decision"] == "allow" and result["type"] == "final"
    assert result["request_id"] == envelope["params"]["request_id"].lower()
    assert "signature" not in result and "chain_hash" not in result
    assert result["payload"]["status"] == "ok"
    assert result["payload"]["server_timestamp"] == "2026-10-17T12:00:00.000Z"


def _counting():
    calls = {"resolver": 0, "binding": 0, "handler": 0}

    def resolver(key_id):
        calls["resolver"] += 1
        raise OSError("key store down")

    def binding(session_id):
        calls["binding"] += 1
        raise OSError("binding down")

    def handler(accepted):
        calls["handler"] += 1
        raise AssertionError("ping must not reach the decision slot")

    return calls, guardian(resolver=resolver, binding=binding, handler=handler)


def _break_signature_value(envelope):
    envelope["params"]["signature"]["value"] = "!!"


def _drop_key_id(envelope):
    del envelope["params"]["signature"]["key_id"]


@pytest.mark.parametrize("variant", [
    {},
    {"signed": True},
    {"signed": True, "key_id": "k2"},
    {"session": UNKNOWN_SESSION},
    {"timestamp": offset(-86_400_000)},
    {"change": lambda e: e["params"].update(acs_version="0.2.0")},
    {"change": lambda e: e["params"].update(signature={"algorithm": "ECDSA-P256",
                                                       "value": "x", "key_id": "k1"})},
    {"change": lambda e: e["params"].update(signature={"algorithm": "HMAC-SHA256"})},
    {"change": lambda e: e["params"].update(signature="not-an-object")},
], ids=["unsigned", "signed", "wrong-key", "no-session", "stale", "other-version",
        "unsupported-algorithm", "signature-missing-members", "signature-not-object"])
def test_ping_always_allows_when_authentication_would_fail(variant):
    calls, core = _counting()
    envelope = _ping(**variant)
    reply = send(core, envelope)
    _assert_allow(reply, envelope)
    assert calls == {"resolver": 0, "binding": 0, "handler": 0}


@pytest.mark.parametrize("tamper", [_break_signature_value, _drop_key_id],
                         ids=["bad-value", "no-key-id"])
def test_a_tampered_signature_on_a_ping_is_ignored(tamper):
    envelope = _ping(signed=True)
    tamper(envelope)
    _assert_allow(send(guardian(), envelope), envelope)


def test_ping_echoes():
    envelope = _ping(payload={"echo": "rtt-42"})
    assert send(guardian(), envelope)["result"]["payload"] == {
        "status": "ok", "echo": "rtt-42", "server_timestamp": "2026-10-17T12:00:00.000Z"}
    envelope = _ping()
    assert "echo" not in send(guardian(), envelope)["result"]["payload"]


def test_ping_changes_no_state():
    reached = []
    core = established(handler=reached.append)  # returns None: -32603 once reached
    request_id = "0f8e2d9c-3b4a-4c5d-8e6f-7a8b9c0d1e2f"
    envelope = _ping(request_id=request_id)
    _assert_allow(send(core, envelope), envelope)
    _assert_allow(send(core, envelope), envelope)  # a repeated ping is still allowed
    # its request_id wasn't recorded: a hook may use it (it reaches the handler)
    assert code(send(core, request(request_id=request_id))) == -32603 and len(reached) == 1
    # and a ping creates no session
    fresh = guardian()
    send(fresh, _ping(session=SESSION))
    assert code(send(fresh, request())) == -32003


@pytest.mark.parametrize("data,expected", [
    (b"{", -32700),
    (raw({"jsonrpc": "2.0", "method": "system/ping", "id": 1}), -32600),
    (raw(_ping(payload={"echo": "x" * 257})), -32602),
    (raw(_ping(payload={"echo": 5})), -32602),
    (raw(_ping(change=lambda e: e["params"].update(timestamp="yesterday"))), -32602),
    (raw(_ping(change=lambda e: e["params"]["metadata"].pop("session_id"))), -32602),
], ids=["unparseable", "no-params", "echo-too-long", "echo-not-string", "bad-timestamp",
        "no-session-id"])
def test_a_malformed_ping_gets_only_json_rpc_codes(data, expected):
    reply = json.loads(guardian().handle(data).decode("utf-8"))
    assert code(reply) == expected
    assert not -32099 <= code(reply) <= -32000


def test_ping_reply_bytes_are_utf8_json_without_bom():
    data = guardian().handle(raw(_ping(payload={"echo": "é"})))
    assert not data.startswith(b"\xef\xbb\xbf")
    assert "é".encode("utf-8") in data
