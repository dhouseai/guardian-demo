# component: p4_security_test_suite
# role: acs_t03_request_integrity_tests
# consumes: guardian/acs_guardian, guardian/shared/acs, tests/fixtures/acs/v0.1.0/envelopes
# produces: pytest_results
# db_role: none

"""F16-T03: envelope and schema validation, batching, signatures and the
session-to-key binding, skew and replay (C-11, C-12, C-37, C-38, C-41;
FC8, FC9, FC10 server side). Every case checks the exact wire code and the
externally visible reply shape. The T01 fixtures are read, never changed."""

import json
from pathlib import Path

import pytest

from guardian.shared.acs.builders import build_response
from tests.unit.acs_guardian.conftest import (
    BOUND,
    KEYS,
    NOW,
    SENTINEL,
    SESSION_2,
    code,
    established,
    guardian,
    hello_request,
    offset,
    raw,
    request,
    send,
)

ENVELOPES = Path(__file__).resolve().parents[2] / "fixtures" / "acs" / "v0.1.0" / "envelopes"


def _handle(core, data: bytes) -> dict:
    return json.loads(core.handle(data).decode("utf-8"))


def _allow_handler(accepted):
    request_ = accepted.request.validated
    return build_response(envelope_id=request_["id"],
                          request_id=request_["params"]["request_id"], decision="allow")


def _fail(*_args):
    raise OSError(SENTINEL)


@pytest.mark.parametrize("data,expected", [
    (b"{", -32700), (b"\xef\xbb\xbf{}", -32700), (b'{"a":1,"a":2}', -32700),
    (b"[]", -32600), (b"[" + raw(request()) + b"]", -32600), (b'"x"', -32600),
    (b"{}", -32600),
], ids=["truncated", "bom", "duplicate", "empty-batch", "batch", "string", "empty-object"])
def test_unparseable_batch_and_non_requests_reply_with_a_null_id(data, expected):
    reply = _handle(established(), data)
    assert code(reply) == expected and reply["id"] is None


def test_input_over_the_byte_cap_is_refused_before_parsing():
    reply = _handle(guardian(max_request_bytes=64), raw(request()))
    assert code(reply) == -32700


@pytest.mark.parametrize("fixture,expected", [
    ("request-missing-params", -32600), ("request-wrong-jsonrpc", -32600),
    ("request-method-outside-namespaces", -32600), ("request-id-null", -32600),
    ("request-unknown-top-level-member", -32004),
    ("request-bad-acs-version", -32602), ("request-metadata-missing-session-id", -32602),
    ("request-nonce-too-short", -32602), ("request-payload-not-object", -32602),
    ("request-signature-unknown-algorithm", -32004),
    ("request-signature-missing-key-id", -32004),
])
def test_t01_invalid_request_fixtures_never_pass(fixture, expected):
    # request-unknown-top-level-member is schema-invalid as a fixture, but the
    # pinned prose ignores the member (U-9); unsigned, it fails at the signature.
    envelope = json.loads((ENVELOPES / "invalid" / f"{fixture}.json").read_text("utf-8"))
    assert code(send(established(), envelope)) == expected


@pytest.mark.parametrize("fixture", ["request-minimal", "request-full-signed",
                                     "request-unknown-nested-fields"])
def test_t01_valid_fixtures_are_schema_valid_but_not_accepted(fixture):
    # Parseable and schema-valid isn't enough: the fixtures aren't signed with a
    # key bound to an established session.
    envelope = json.loads((ENVELOPES / "valid" / f"{fixture}.json").read_text("utf-8"))
    reply = send(established(), envelope)
    assert code(reply) == -32004 and reply["id"] == envelope["id"]


def _tamper_payload(envelope):
    envelope["params"]["payload"]["text"] = "changed"


@pytest.mark.parametrize("tamper", [
    _tamper_payload,
    lambda e: e.update(method="steps/agentResponse"),
    lambda e: e.update(id=2),
    lambda e: e["params"]["metadata"].update(session_id=SESSION_2),
    lambda e: e["params"].update(request_id=e["params"]["request_id"].upper()),
    lambda e: e["params"]["signature"].update(value="A" * 43 + "="),
    lambda e: e["params"]["signature"].update(algorithm="ECDSA-P256"),
    lambda e: e["params"].pop("signature"),
    lambda e: e.update(x_added="member"),
], ids=["payload", "method", "id", "session", "request-id-case", "value", "algorithm",
        "removed", "added-member"])
def test_tampering_is_signature_invalid(tamper):
    core = established(handler=_allow_handler)
    envelope = request()
    tamper(envelope)
    reply = send(core, envelope)
    assert reply["error"] == {"code": -32004, "message": "SIGNATURE_INVALID"}
    assert reply["id"] == envelope["id"]


def test_a_key_not_bound_to_the_session_is_refused():
    # k2 is valid (bound to SESSION_2) but SESSION is bound to k1: a key holder
    # can't sign under another client's session (T02 spec §7 binding).
    core = established(handler=_allow_handler)
    assert code(send(core, request(key_id="k2"))) == -32004
    assert "result" in send(core, request(session=SESSION_2, key_id="k2"))


def test_unknown_key_id_and_unbound_session_are_signature_invalid():
    core = established(resolver=lambda key_id: {**KEYS, "k9": bytes(32)}[key_id])
    reply = send(core, request(key_id="k8", ikm=bytes(32)))
    assert reply["error"] == {"code": -32004, "message": "SIGNATURE_INVALID"}
    unbound = "99999999-9999-4999-8999-999999999999"
    assert code(send(core, request(session=unbound, key_id="k9", ikm=bytes(32)))) == -32004


@pytest.mark.parametrize("resolver,binding", [
    (_fail, BOUND.__getitem__),
    (lambda key_id: SENTINEL.encode(), BOUND.__getitem__),
    (KEYS.__getitem__, _fail),
    (KEYS.__getitem__, lambda session: None),
], ids=["resolver-fails", "ikm-too-short", "binding-fails", "binding-not-str"])
def test_guardian_key_faults_are_internal_and_leak_nothing(resolver, binding, caplog):
    core = guardian(resolver=resolver, binding=binding)
    reply = send(core, request("handshake/hello", payload={
        "acs_versions_supported": ["0.1.0"], "methods_implemented": [],
        "transports_supported": ["http"], "provenance_producer": "none"}))
    assert reply == {"jsonrpc": "2.0", "id": 1,
                     "error": {"code": -32603, "message": "Internal error"}}
    assert SENTINEL not in caplog.text


@pytest.mark.parametrize("ms", [-300_000, 300_000, 0])
def test_timestamps_inside_the_window_are_accepted(ms):
    core = established(handler=_allow_handler)
    assert "result" in send(core, request(timestamp=offset(ms)))


@pytest.mark.parametrize("ms", [-300_001, 300_001, -86_400_000])
def test_timestamps_outside_the_window_are_refused(ms):
    reply = send(established(handler=_allow_handler), request(timestamp=offset(ms)))
    assert reply["error"] == {"code": -32006, "message": "TIMESTAMP_OUT_OF_WINDOW",
                              "data": {"skew_window_ms": 300_000}}


def test_a_configured_window_is_enforced_and_reported():
    core = established(handler=_allow_handler, skew_window_ms=1_000)
    reply = send(core, request(timestamp=offset(1_001)))
    assert reply["error"]["data"] == {"skew_window_ms": 1_000}
    assert "result" in send(core, request(timestamp=offset(1_000)))


def test_a_handshake_outside_the_window_is_refused():
    assert code(send(guardian(), hello_request(timestamp=offset(-300_001)))) == -32006


def test_duplicate_request_id_is_replay_detected_including_case_variants():
    core = established(handler=_allow_handler)
    first = request()
    assert "result" in send(core, first)
    assert send(core, first)["error"] == {"code": -32005, "message": "REPLAY_DETECTED"}
    upper = first["params"]["request_id"].upper()
    assert code(send(core, request(request_id=upper))) == -32005


def test_replay_state_is_per_session():
    core = established(handler=_allow_handler)
    request_id = "0f8e2d9c-3b4a-4c5d-8e6f-7a8b9c0d1e2f"
    assert "result" in send(core, request(request_id=request_id))
    assert "result" in send(core, request(session=SESSION_2, key_id="k2", request_id=request_id))
    assert code(send(core, request(session=SESSION_2, key_id="k2",
                                   request_id=request_id))) == -32005


def test_a_refused_request_does_not_consume_its_request_id():
    core = established(handler=_allow_handler)
    request_id = "0f8e2d9c-3b4a-4c5d-8e6f-7a8b9c0d1e2f"
    assert code(send(core, request(request_id=request_id, timestamp=offset(-400_000)))) == -32006
    assert code(send(core, request(request_id=request_id, key_id="k2"))) == -32004
    assert "result" in send(core, request(request_id=request_id))


def test_replay_capacity_fails_closed():
    core = established(handler=_allow_handler, max_requests_per_session=2)
    assert "result" in send(core, request())  # the handshake used the first slot
    reply = send(core, request())
    assert reply["error"] == {"code": -32603, "message": "Internal error"}


def test_concurrent_copies_of_one_request_are_admitted_once():
    from concurrent.futures import ThreadPoolExecutor
    core = established(handler=_allow_handler)
    data = raw(request())
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda _: _handle(core, data), range(32)))
    assert sum("result" in reply for reply in replies) == 1
    assert {code(reply) for reply in replies if "error" in reply} == {-32005}


def test_clock_is_read_per_request():
    times = iter([NOW, offset(400_000)])
    stepping = guardian(handler=_allow_handler, clock=lambda: next(times))
    assert "result" in send(stepping, hello_request())
    assert code(send(stepping, request())) == -32006
