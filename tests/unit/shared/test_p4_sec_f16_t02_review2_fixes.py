# component: p4_security_test_suite
# role: acs_t02_second_code_review_regressions
# consumes: guardian/shared/acs (signing, kdf, envelope, builders, schemas), pyproject.toml,
#           requirements-acs.txt
# produces: pytest_results
# db_role: none

"""F16-T02: regressions for the second /code-review high, 2026-10-17
(decomposition §I.18.8). Fixed: 1 (VERIFIED didn't say which key_id
verified, so a caller couldn't check the session-to-key binding), 2 (a
response with both result and error could verify), 3 (resolver failures and
bad IKM from the resolver were sig.*, -32004, and lost their cause), 4 (a
naive or non-datetime builder timestamp was a bare error), 7 (the acs extra
didn't pin jsonschema's dependencies), 8 (the reply id was worked out on
success too), 10 (two _BODY tables, two session_id extractions). Declined: 5,
6 and 9."""

import json
import tomllib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from guardian.shared.acs import envelope as envelope_module
from guardian.shared.acs import schemas, signing
from guardian.shared.acs.builders import build_request, build_response
from guardian.shared.acs.envelope import parse_request
from guardian.shared.acs.errors import AcsError, wire_code, wire_error
from guardian.shared.acs.signing import (
    Outcome,
    Verification,
    sign_request,
    sign_response,
    verify_request,
    verify_response,
)

REPO = Path(__file__).resolve().parents[3]
CAP = 1 << 20
IKM = bytes(range(32))
KEYS = {"k1": IKM, "k2": bytes(range(1, 33))}
SESSION = "01234567-89ab-4def-8123-456789abcdef"
REQUEST_ID = "0f8e2d9c-3b4a-4c5d-8e6f-7a8b9c0d1e2f"
SENTINEL = "key-store-sentinel-7f3a"


def _request(**overrides) -> dict:
    arguments = {"envelope_id": 1, "method": "steps/userMessage", "session_id": SESSION,
                 "agent_id": "hera-test-agent", "payload": {"text": "hello"},
                 "request_id": REQUEST_ID, **overrides}
    return build_request(**arguments)


def _response() -> dict:
    return build_response(envelope_id=1, request_id=REQUEST_ID, decision="allow")


def _refusal(call) -> AcsError:
    with pytest.raises(AcsError) as caught:
        call()
    return caught.value


# Finding 1: VERIFIED names the key_id that verified, for the caller's binding check.

@pytest.mark.parametrize("key_id", ["k1", "k2"])
def test_verified_carries_the_key_id(key_id):
    request = sign_request(_request(), key_id=key_id, ikm=KEYS[key_id])
    result = verify_request(request, resolver=KEYS.__getitem__)
    assert result.verified and result.key_id == key_id
    response = sign_response(_response(), session_id=SESSION, key_id=key_id, ikm=KEYS[key_id])
    assert verify_response(response, session_id=SESSION, resolver=KEYS.__getitem__).key_id == \
        key_id


def test_another_key_for_the_session_is_visible_to_the_caller():
    # T02 verifies any key the resolver knows; the caller (T03, T12) rejects
    # one that isn't bound to the session. The key_id makes that possible.
    bound = {SESSION: "k1"}
    result = verify_request(sign_request(_request(), key_id="k2", ikm=KEYS["k2"]),
                            resolver=KEYS.__getitem__)
    assert result.verified and result.key_id != bound[SESSION]


def test_only_verified_carries_a_key_id():
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    signed["params"]["payload"]["text"] = "tampered"
    assert verify_request(signed, resolver=KEYS.__getitem__).key_id is None
    assert verify_request(_request(), resolver=KEYS.__getitem__).key_id is None  # ABSENT


# Finding 2: a response carrying both result and error never verifies.

def test_result_and_error_together_are_invalid():
    signed = sign_response(_response(), session_id=SESSION, key_id="k1", ikm=IKM)
    both = {**signed, "error": wire_error("internal.x")}
    result = verify_response(both, session_id=SESSION, resolver=KEYS.__getitem__)
    assert result.outcome is Outcome.INVALID and result.reason == "sig.malformed_envelope"
    assert verify_response({**_response(), "error": wire_error("internal.x")}, session_id=SESSION,
                           resolver=KEYS.__getitem__).reason == "sig.malformed_envelope"
    error_only = {"jsonrpc": "2.0", "id": 1, "error": wire_error("internal.x")}
    assert verify_response(error_only, session_id=SESSION, resolver=KEYS.__getitem__).outcome \
        is Outcome.NOT_VERIFIED_ERROR_RESPONSE


# Finding 3: the verifier's key store and IKM are internal.* (-32603), with the cause kept.

def test_resolver_failure_is_internal_and_keeps_its_cause():
    failure = RuntimeError(f"key store unreachable: {SENTINEL}")

    def broken(_key_id):
        raise failure
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    result = verify_request(signed, resolver=broken)
    assert result.outcome is Outcome.INVALID and result.reason == "internal.key_resolution_failed"
    assert wire_code(result.reason) == -32603 and result.cause is failure
    assert SENTINEL not in repr(result) and SENTINEL not in json.dumps(wire_error(result.reason))
    response = sign_response(_response(), session_id=SESSION, key_id="k1", ikm=IKM)
    assert verify_response(response, session_id=SESSION, resolver=broken).reason == \
        "internal.key_resolution_failed"


def test_unknown_key_id_stays_sig_and_keeps_the_key_error():
    signed = sign_request(_request(), key_id="k9", ikm=IKM)
    result = verify_request(signed, resolver=KEYS.__getitem__)
    assert result.reason == "sig.unknown_key_id" and wire_code(result.reason) == -32004
    assert isinstance(result.cause, KeyError)


@pytest.mark.parametrize("ikm,reason", [
    (bytes(16), "internal.ikm_too_short"),
    (bytearray(32), "internal.ikm_type"),
    ("x" * 32, "internal.ikm_type"),
    (None, "internal.ikm_type"),
], ids=["short", "bytearray", "str", "none"])
def test_bad_ikm_from_the_resolver_is_internal(ikm, reason):
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    result = verify_request(signed, resolver=lambda _key_id: ikm)
    assert result.reason == reason and wire_code(result.reason) == -32603


def test_the_cause_doesnt_change_equality():
    assert Verification(Outcome.INVALID, "internal.x", cause=OSError("a")) == \
        Verification(Outcome.INVALID, "internal.x", cause=OSError("b"))


# Finding 4: builder timestamps that aren't aware datetimes are internal.build_invalid.

@pytest.mark.parametrize("timestamp,cause", [
    (datetime(2026, 10, 16, 12), ValueError),                      # naive
    ("2026-10-16T12:00:00.000Z", type(None)),                      # a string
    (0, type(None)),                                               # falsy: was replaced by now
    (date(2026, 10, 16), type(None)),                              # a date, not a datetime
    (datetime.min.replace(tzinfo=timezone(timedelta(hours=5))), OverflowError),
], ids=["naive", "string", "zero", "date", "out-of-range"])
def test_bad_builder_timestamps_are_build_invalid(timestamp, cause):
    refusal = _refusal(lambda: _request(timestamp=timestamp))
    assert refusal.reason == "internal.build_invalid"
    assert type(refusal.__cause__) is cause


def test_an_aware_builder_timestamp_is_converted_to_utc():
    moment = datetime(2026, 10, 16, 21, 0, 0, 123456, tzinfo=timezone(timedelta(hours=9)))
    assert _request(timestamp=moment)["params"]["timestamp"] == "2026-10-16T12:00:00.123Z"


# Finding 7: the acs extra carries the same seven exact pins as requirements-acs.txt.

def _hash_pinned() -> set:
    lines = (REPO / "requirements-acs.txt").read_text(encoding="utf-8").splitlines()
    return {line.removesuffix("\\").strip() for line in lines
            if line and not line.startswith(("#", " "))}


def test_the_acs_extra_pins_what_requirements_acs_pins():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extra = project["optional-dependencies"]["acs"]
    assert len(extra) == len(set(extra)) == 7
    assert set(extra) == _hash_pinned()
    assert all("==" in pin for pin in extra)


# Finding 8: the reply id is worked out only when a check fails.

def test_reply_id_is_computed_only_on_failure(monkeypatch):
    calls = []
    real = envelope_module._reply_id
    monkeypatch.setattr(envelope_module, "_reply_id", lambda value: calls.append(1) or real(value))
    raw = json.dumps(sign_request(_request(), key_id="k1", ikm=IKM)).encode()
    parse_request(raw, max_bytes=CAP)
    assert calls == []
    bad = json.loads(raw)
    bad["params"]["request_id"] = "nope"
    refusal = _refusal(lambda: parse_request(json.dumps(bad).encode(), max_bytes=CAP))
    assert refusal.reason == "params.request_id_format" and refusal.reply_id == 1
    assert calls == [1]


# Finding 10: one BODY table, one session_id extraction; session_info still runs first.

def test_one_body_table():
    assert signing.BODY is schemas.BODY and envelope_module.BODY is schemas.BODY
    assert not hasattr(signing, "_BODY") and not hasattr(envelope_module, "_BODY")


@pytest.mark.parametrize("shape", [
    None, [], {}, {"params": []}, {"params": {}}, {"params": {"metadata": 5}},
])
def test_session_id_of_malformed_shapes(shape):
    assert signing._session_id_of(shape) is None


def test_bad_session_is_refused_before_the_resolver_runs():
    calls = []
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    signed["params"]["metadata"]["session_id"] = "not-a-uuid"
    result = verify_request(signed, resolver=lambda key_id: calls.append(key_id) or IKM)
    assert result.reason == "sig.session_id_invalid" and calls == []
