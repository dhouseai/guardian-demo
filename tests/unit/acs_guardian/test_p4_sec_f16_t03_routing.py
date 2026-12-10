# component: p4_security_test_suite
# role: acs_t03_routing_and_decision_slot_tests
# consumes: guardian/acs_guardian, guardian/shared/acs (builders, signing, errors)
# produces: pytest_results
# db_role: none

"""F16-T03: method routing, session and capability checks, the negotiated
version, the error registry extension (C-03, C-10, C-12), and the decision
slot T05 will fill: no handler means no allow, only fully admitted requests
reach a handler, and a handler's output is validated and signed."""

import pytest

from guardian.shared.acs.builders import build_error_response, build_response
from guardian.shared.acs.errors import WIRE_MESSAGES, wire_code, wire_error
from guardian.shared.acs.signing import verify_response
from tests.unit.acs_guardian.conftest import (
    KEYS,
    SESSION,
    code,
    established,
    guardian,
    request,
    send,
)


def _result(accepted, **kwargs):
    validated = accepted.request.validated
    return build_response(envelope_id=validated["id"],
                          request_id=validated["params"]["request_id"], **kwargs)


def test_no_decision_engine_means_no_allow():
    reply = send(established(), request())
    assert reply["error"] == {"code": -32603, "message": "Internal error"}


def test_only_admitted_requests_reach_the_handler_and_the_reply_is_signed():
    seen = []

    def handler(accepted):
        seen.append(accepted)
        return _result(accepted, decision="deny", reasoning="policy says no")

    core = established(handler=handler)
    assert code(send(core, request(signed=False))) == -32004
    assert code(send(core, request(key_id="k2"))) == -32004
    assert seen == []
    envelope = request()
    reply = send(core, envelope)
    assert len(seen) == 1 and seen[0].key_id == "k1"
    assert seen[0].session.session_id == SESSION
    assert seen[0].session.methods_evaluated == ("steps/userMessage", "steps/agentResponse")
    assert reply["result"]["decision"] == "deny"
    verification = verify_response(reply, session_id=SESSION, resolver=KEYS.__getitem__)
    assert verification.verified and verification.key_id == "k1"


def test_a_hook_needs_an_established_session():
    reply = send(guardian(handler=lambda a: _result(a, decision="allow")), request())
    assert reply["error"] == {"code": -32003, "message": "CAPABILITY_NOT_NEGOTIATED"}


def test_a_method_the_client_did_not_declare_is_not_negotiated():
    core = established(handler=lambda a: _result(a, decision="allow"))
    assert code(send(core, request("steps/toolCallRequest"))) == -32003


@pytest.mark.parametrize("method", ["system/handshake_renegotiate", "system/other",
                                    "handshake/bye"])
def test_undefined_system_and_handshake_methods_are_method_not_found(method):
    reply = send(established(handler=lambda a: _result(a, decision="allow")), request(method))
    assert reply["error"] == {"code": -32601, "message": "Method not found"}


def test_a_hook_must_use_the_negotiated_version():
    core = established(handler=lambda a: _result(a, decision="allow"))
    envelope = request(change=lambda e: e["params"].update(acs_version="0.1.3"))
    reply = send(core, envelope)  # -32602, not the handshake's -32001 (review finding 5)
    assert reply["error"] == {"code": -32602, "message": "Invalid params"}


def _wrong_request_id(accepted):
    validated = accepted.request.validated
    return build_response(envelope_id=validated["id"],
                          request_id="00000000-0000-4000-8000-000000000001", decision="allow")


def _wrong_id(accepted):
    validated = accepted.request.validated
    return build_response(envelope_id="1", request_id=validated["params"]["request_id"],
                          decision="allow")


def _deny_without_reasoning(accepted):
    reply = _result(accepted, decision="allow")
    reply["result"]["decision"] = "deny"
    return reply


def _already_signed(accepted):
    reply = _result(accepted, decision="allow")
    reply["result"]["signature"] = {"algorithm": "HMAC-SHA256", "value": "A" * 43 + "=",
                                    "key_id": "k1"}
    return reply


def _raises(accepted):
    raise RuntimeError("engine detail")


@pytest.mark.parametrize("handler", [
    _wrong_request_id, _wrong_id, _deny_without_reasoning, _already_signed, _raises,
    lambda accepted: None, lambda accepted: {"jsonrpc": "2.0", "id": 1},
], ids=["wrong-request-id", "wrong-id", "deny-without-reasoning", "already-signed",
        "raises", "none", "neither-result-nor-error"])
def test_bad_handler_output_fails_closed(handler):
    reply = send(established(handler=handler), request())
    assert reply == {"jsonrpc": "2.0", "id": 1,
                     "error": {"code": -32603, "message": "Internal error"}}


def test_a_handler_error_response_passes_unsigned():
    core = established(handler=lambda a: build_error_response("session.refused", reply_id=1))
    assert send(core, request())["error"] == {"code": -32000, "message": "SESSION_REFUSED"}


@pytest.mark.parametrize("reason,expected", [
    ("method.not_found", -32601), ("session.refused", -32000), ("version.unsupported", -32001),
    ("provenance.required", -32002), ("capability.no_session", -32003),
    ("sig.missing", -32004), ("sig.key_not_bound", -32004), ("replay.duplicate", -32005),
    ("skew.out_of_window", -32006), ("internal.no_decision_engine", -32603),
    ("chain.missing_predecessor", -32603),
])
def test_registry_maps_the_t03_reasons(reason, expected):
    assert wire_code(reason) == expected
    assert wire_error(reason) == {"code": expected, "message": WIRE_MESSAGES[expected]}


def test_registry_messages_are_the_pinned_names():
    assert {code_: WIRE_MESSAGES[code_] for code_ in range(-32006, -31999)} == {
        -32000: "SESSION_REFUSED", -32001: "UNSUPPORTED_VERSION", -32002: "PROVENANCE_REQUIRED",
        -32003: "CAPABILITY_NOT_NEGOTIATED", -32004: "SIGNATURE_INVALID",
        -32005: "REPLAY_DETECTED", -32006: "TIMESTAMP_OUT_OF_WINDOW"}
