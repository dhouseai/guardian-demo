# component: p4_security_test_suite
# role: acs_t02_hkdf_and_signature_gate
# consumes: guardian/shared/acs/kdf.py, guardian/shared/acs/signing.py
# produces: pytest_results
# db_role: none

"""F16-T02: HKDF session keys and HMAC-SHA256 signatures (spec §7, §8;
T02-5, T02-7). The fixed HERA vectors (OI-13) were computed on 2026-10-16
twice, independently: a stdlib RFC 5869 script and the OpenSSL 3.5.4 CLI
(`openssl kdf ... HKDF`, `openssl mac ... HMAC`), which agreed (decomposition
§I.18). Test keys are synthetic; no real key material."""

import base64
import json
import uuid
from pathlib import Path

import pytest

from guardian.shared.acs import kdf
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.kdf import LABEL, derive_session_key, hkdf_sha256, session_info
from guardian.shared.acs.signing import (
    Outcome,
    sign_request,
    sign_response,
    signed_input,
    verify_request,
    verify_response,
)

REPO = Path(__file__).resolve().parents[3]
ENVELOPES = REPO / "tests" / "fixtures" / "acs" / "v0.1.0" / "envelopes"

IKM = bytes(range(32))
SESSION = "01234567-89ab-4def-8123-456789abcdef"
FIXED_KEY = "cfc3731d545a1519b7005fc33d849f29aae3ff3e304cf01c23d7a88682100743"
FIXED_KEY_BYTES_LE = "69aaa48f51fa95f621c064d5612061be22c4896aacbaf9c1c7628a6936025b89"
FIXED_INFO = ("48455241204143532076302e312e3020484d41432d5348413235362073657373696f6e206b6579"
              "000123456789ab4def8123456789abcdef")
FIXED_ENVELOPE = {
    "jsonrpc": "2.0", "id": 1, "method": "steps/userMessage",
    "params": {
        "acs_version": "0.1.0", "request_id": "0f8e2d9c-3b4a-4c5d-8e6f-7a8b9c0d1e2f",
        "timestamp": "2026-10-16T12:00:00.000Z",
        "metadata": {"agent_id": "hera-test-agent", "session_id": SESSION},
        "payload": {"text": "hello"},
    },
}
FIXED_CANONICAL = (
    b'{"id":1,"jsonrpc":"2.0","method":"steps/userMessage","params":{"acs_version":"0.1.0",'
    b'"metadata":{"agent_id":"hera-test-agent","session_id":"01234567-89ab-4def-8123-'
    b'456789abcdef"},"payload":{"text":"hello"},"request_id":"0f8e2d9c-3b4a-4c5d-8e6f-'
    b'7a8b9c0d1e2f","timestamp":"2026-10-16T12:00:00.000Z"}}')
FIXED_TAG_B64 = "4vMK/d9/v7kmbA0nkpC8ingFMMyYzPsisNe+S4r1uP0="
KEYS = {"k1": IKM, "k2": bytes(range(1, 33))}


def resolver(key_id: str) -> bytes:
    return KEYS[key_id]


def _fixture(name: str) -> dict:
    return json.loads((ENVELOPES / "valid" / f"{name}.json").read_bytes())


def _request() -> dict:
    return json.loads(json.dumps(FIXED_ENVELOPE))


@pytest.mark.parametrize("ikm,salt,info,length,okm", [
    ("0b" * 22, "000102030405060708090a0b0c", "f0f1f2f3f4f5f6f7f8f9", 42,
     "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"),
    (bytes(range(0x00, 0x50)).hex(), bytes(range(0x60, 0xb0)).hex(),
     bytes(range(0xb0, 0x100)).hex(), 82,
     "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c"
     "59045a99cac7827271cb41c65e590e09da3275600c2f09b8367793a9aca3db71"
     "cc30c58179ec3e87c14c01d5c1f3434f1d87"),
    ("0b" * 22, "", "", 42,
     "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8"),
])
def test_rfc5869_appendix_a_sha256(ikm, salt, info, length, okm):
    out = hkdf_sha256(bytes.fromhex(ikm), salt=bytes.fromhex(salt),
                      info=bytes.fromhex(info), length=length)
    assert out.hex() == okm


def test_fixed_hera_derivation_vector():
    assert len(LABEL) == 39
    assert session_info(SESSION).hex() == FIXED_INFO and len(session_info(SESSION)) == 56
    assert derive_session_key(IKM, SESSION).hex() == FIXED_KEY
    assert derive_session_key(IKM, SESSION.upper()).hex() == FIXED_KEY


@pytest.mark.parametrize("info", [
    LABEL + b"\x00" + uuid.UUID(SESSION).bytes_le,           # byte order
    LABEL + uuid.UUID(SESSION).bytes,                          # no separator
    LABEL.replace(b"v0.1.0", b"v0.1.1") + b"\x00" + uuid.UUID(SESSION).bytes,
])
def test_derivation_mutants_change_the_key(info):
    assert hkdf_sha256(IKM, salt=b"", info=info, length=32).hex() != FIXED_KEY
    le = LABEL + b"\x00" + uuid.UUID(SESSION).bytes_le
    assert hkdf_sha256(IKM, salt=b"", info=le, length=32).hex() == FIXED_KEY_BYTES_LE
    assert hkdf_sha256(IKM, salt=b"\x01", info=session_info(SESSION),
                       length=32).hex() != FIXED_KEY


def test_fixed_hmac_vector():
    assert signed_input(FIXED_ENVELOPE, "request") == FIXED_CANONICAL
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    assert signed["params"]["signature"] == {
        "algorithm": "HMAC-SHA256", "value": FIXED_TAG_B64, "key_id": "k1"}
    assert verify_request(signed, resolver=resolver).verified
    assert "signature" not in FIXED_ENVELOPE["params"]  # the input wasn't mutated


@pytest.mark.parametrize("ikm,reason", [
    (bytes(31), "internal.ikm_too_short"),
    (bytearray(32), "internal.ikm_type"),
    ("x" * 32, "internal.ikm_type"),
])
def test_bad_ikm_refused(ikm, reason):
    with pytest.raises(AcsError) as caught:
        derive_session_key(ikm, SESSION)
    assert caught.value.reason == reason


@pytest.mark.parametrize("session_id", [
    "sess-1", "0123456789ab4def8123456789abcdef", "{" + SESSION + "}", "urn:uuid:" + SESSION,
    SESSION + "\n", "00000000-0000-0000-0000-000000000000",
    "ffffffff-ffff-ffff-ffff-ffffffffffff", None, 7,
])
def test_invalid_session_id_refused_before_resolver(session_id):
    envelope = sign_request(_request(), key_id="k1", ikm=IKM)
    envelope["params"]["metadata"]["session_id"] = session_id
    calls = []
    result = verify_request(envelope, resolver=lambda k: calls.append(k) or IKM)
    assert (result.outcome, result.reason) == (Outcome.INVALID, "sig.session_id_invalid")
    assert calls == []


def _tampered(change) -> dict:
    envelope = sign_request(_request(), key_id="k1", ikm=IKM)
    change(envelope)
    return envelope


@pytest.mark.parametrize("change", [
    lambda e: e.update(id=2),
    lambda e: e.update(id="1"),
    lambda e: e.update(method="steps/agentResponse"),
    lambda e: e["params"]["payload"].update(text="hullo"),
    lambda e: e["params"].update(request_id=e["params"]["request_id"].upper()),
    lambda e: e.update(x_added=True),
    lambda e: e.update(signature="top-level member named signature"),
])
def test_tampering_fails(change):
    result = verify_request(_tampered(change), resolver=resolver)
    assert (result.outcome, result.reason) == (Outcome.INVALID, "sig.tag_mismatch")


def test_lifted_into_another_session_and_wrong_key_fail():
    other = str(uuid.uuid4())
    lifted = _tampered(lambda e: e["params"]["metadata"].update(session_id=other))
    assert verify_request(lifted, resolver=resolver).reason == "sig.tag_mismatch"
    wrong = _tampered(lambda e: e["params"]["signature"].update(key_id="k2"))
    assert verify_request(wrong, resolver=resolver).reason == "sig.tag_mismatch"


def test_signature_covers_the_exact_received_request_id():
    envelope = _request()
    envelope["params"]["request_id"] = envelope["params"]["request_id"].upper()
    signed = sign_request(envelope, key_id="k1", ikm=IKM)
    assert verify_request(signed, resolver=resolver).verified
    signed["params"]["request_id"] = signed["params"]["request_id"].lower()
    assert verify_request(signed, resolver=resolver).reason == "sig.tag_mismatch"


def test_unknown_members_stay_in_the_signed_input():
    fixture = json.loads((ENVELOPES / "invalid" / "request-unknown-top-level-member.json")
                         .read_bytes())
    signed = sign_request(fixture, key_id="k1", ikm=IKM)
    assert verify_request(signed, resolver=resolver).verified
    del signed["x_t01_unknown"]
    assert verify_request(signed, resolver=resolver).reason == "sig.tag_mismatch"


def test_members_inside_the_signature_object_are_not_authenticated():
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    signed["params"]["signature"]["x_extra"] = "not covered"
    assert verify_request(signed, resolver=resolver).verified


@pytest.mark.parametrize("algorithm", [
    "ECDSA-P256", "RSA-PSS-SHA256", "ML-DSA-65", "ML-DSA-44", "ML-DSA-87", "SLH-DSA-128s",
    "SLH-DSA-128f", "ML-DSA-65+ECDSA-P256", "ML-DSA-65+RSA-PSS-SHA256", "hmac-sha256", "none",
])
def test_every_other_algorithm_refused(algorithm):
    envelope = _tampered(lambda e: e["params"]["signature"].update(algorithm=algorithm))
    assert verify_request(envelope, resolver=resolver).reason == "sig.unsupported_algorithm"


def _with_value(value: str) -> dict:
    return _tampered(lambda e: e["params"]["signature"].update(value=value))


@pytest.mark.parametrize("value,reason", [
    ("4vMK/d9/v7kmbA0nkpC8ingFMMyYzPsisNe+S4r1uP0é", "sig.value_not_ascii"),
    ("4vMK/d9/v7kmbA0nkpC8ingFMMyYzPsisNe+S4r1uP0", "sig.value_not_base64"),
    ("4vMK/d9/v7kmbA0nkpC8ingFMMyYzPsisNe+S4r1uP0=\n", "sig.value_not_base64"),
    ("4vMK_d9_v7kmbA0nkpC8ingFMMyYzPsisNe-S4r1uP0=", "sig.value_not_base64"),
    ("4vMK /d9/v7kmbA0nkpC8ingFMMyYzPsisNe+S4r1uP0=", "sig.value_not_base64"),
    (base64.b64encode(bytes(31)).decode(), "sig.value_wrong_length"),
    ("4vMK/d9/v7kmbA0nkpC8ingFMMyYzPsisNe+S4r1uP1=", "sig.value_non_canonical_base64"),
    (base64.b64encode(bytes(32)).decode(), "sig.tag_mismatch"),
])
def test_tag_encoding_checks(value, reason):
    assert verify_request(_with_value(value), resolver=resolver).reason == reason


@pytest.mark.parametrize("signature", [
    "string", {"algorithm": "HMAC-SHA256", "value": FIXED_TAG_B64},
    {"algorithm": "HMAC-SHA256", "value": FIXED_TAG_B64, "key_id": 1},
])
def test_malformed_signature_object(signature):
    envelope = _tampered(lambda e: e["params"].update(signature=signature))
    assert verify_request(envelope, resolver=resolver).reason == "sig.malformed_object"


def test_resolver_outcomes():
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    assert verify_request(signed, resolver={}.__getitem__).reason == "sig.unknown_key_id"

    def broken(_key_id):
        raise OSError("disk")
    assert verify_request(signed, resolver=broken).reason == "internal.key_resolution_failed"
    short = verify_request(signed, resolver=lambda k: bytes(16))
    assert short.reason == "internal.ikm_too_short"


def test_canonicalisation_failure_at_verification():
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    signed["params"]["payload"]["n"] = 2**60
    assert verify_request(signed, resolver=resolver).reason == "sig.canonicalisation_failed"


def test_absent_signature_and_malformed_envelope():
    assert verify_request(_request(), resolver=resolver).outcome is Outcome.ABSENT
    for bad in ([], {"params": []}, {}):
        result = verify_request(bad, resolver=resolver)
        assert (result.outcome, result.reason) == (Outcome.INVALID, "sig.malformed_envelope")


def test_response_signing_uses_the_callers_session():
    response = _fixture("response-allow-minimal")
    signed = sign_response(response, session_id=SESSION, key_id="k1", ikm=IKM)
    assert verify_response(signed, session_id=SESSION, resolver=resolver).verified
    other = verify_response(signed, session_id=str(uuid.uuid4()), resolver=resolver)
    assert other.reason == "sig.tag_mismatch"
    signed["result"]["decision"] = "deny"
    assert verify_response(signed, session_id=SESSION, resolver=resolver).reason == \
        "sig.tag_mismatch"
    assert verify_response(response, session_id=SESSION, resolver=resolver).outcome is \
        Outcome.ABSENT


def test_request_signature_replayed_as_a_response_fails():
    request = sign_request(_request(), key_id="k1", ikm=IKM)
    response = _fixture("response-allow-minimal")
    response["result"]["signature"] = request["params"]["signature"]
    assert verify_response(response, session_id=SESSION, resolver=resolver).reason == \
        "sig.tag_mismatch"


def test_error_responses_are_never_verified_or_signed():
    error = _fixture("response-error-null-id")
    result = verify_response(error, session_id=SESSION, resolver=resolver)
    assert result.outcome is Outcome.NOT_VERIFIED_ERROR_RESPONSE and not result.verified
    with pytest.raises(AcsError):
        sign_response(error, session_id=SESSION, key_id="k1", ikm=IKM)


def test_signer_refusals():
    signed = sign_request(_request(), key_id="k1", ikm=IKM)
    for call in (lambda: sign_request(signed, key_id="k1", ikm=IKM),
                 lambda: sign_request(_request(), key_id="", ikm=IKM),
                 lambda: sign_request({"params": "x"}, key_id="k1", ikm=IKM)):
        with pytest.raises(AcsError):
            call()
    bad_session = _request()
    bad_session["params"]["metadata"]["session_id"] = "nope"
    with pytest.raises(AcsError) as caught:
        sign_request(bad_session, key_id="k1", ikm=IKM)
    assert caught.value.reason == "internal.sign_key_invalid"
    assert caught.value.__cause__.reason == "sig.session_id_invalid"


def test_kdf_has_no_key_in_module_state():
    assert not any(isinstance(v, (bytes, bytearray)) and len(v) >= 16
                   for k, v in vars(kdf).items() if k != "LABEL")
