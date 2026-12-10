# component: p4_security_test_suite
# role: acs_t02_code_review_regressions
# consumes: guardian/shared/acs (strict_json, envelope, domain, signing, identifiers, builders)
# produces: pytest_results
# db_role: none

"""F16-T02: regressions for the 2026-10-16 /code-review high findings
(decomposition §I.18). Fixed: 1 (quadratic depth pre-scan), 2 and 9 (an id
outside the domain was echoed and broke the error reply), 3 (domain failures
inside the signature object located as params.*), 4 (shared containers),
5 (signer key faults as sig.*), 6 (deep copy; the shallow-copy assertions
are in the parser tests), 7 (a literal U+FEFF in the BOM check), 10
(uuid_key's fixed params.* reason). Finding 8 (requires-python) was declined:
OI-21 stands."""

import json
import time
from pathlib import Path

import pytest

from guardian.shared.acs.builders import build_error_response, build_request, build_response
from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.domain import check_domain
from guardian.shared.acs.envelope import parse_request, parse_response
from guardian.shared.acs.errors import AcsError, CanonicalisationError, wire_code
from guardian.shared.acs.identifiers import uuid_key
from guardian.shared.acs.signing import sign_request, sign_response
from guardian.shared.acs.strict_json import decode_json, nesting_depth_exceeds

REPO = Path(__file__).resolve().parents[3]
ACS_SRC = REPO / "guardian" / "shared" / "acs"
REQUEST_MINIMAL = REPO / "tests" / "fixtures" / "acs" / "v0.1.0" / "envelopes" / "valid" / \
    "request-minimal.json"
CAP = 1 << 20
IKM = bytes(range(32))
SESSION = "01234567-89ab-4def-8123-456789abcdef"
REQUEST_ID = "0f8e2d9c-3b4a-4c5d-8e6f-7a8b9c0d1e2f"
# Before the fix, 160 KB of these took 13 s; after it, about 0.03 s.
SCAN_BUDGET_S = 1.0


def _request_minimal() -> dict:
    return json.loads(REQUEST_MINIMAL.read_bytes())


def _refusal(call) -> AcsError:
    with pytest.raises(AcsError) as caught:
        call()
    return caught.value


def _signed_request() -> dict:
    envelope = build_request(envelope_id=1, method="steps/userMessage", session_id=SESSION,
                             agent_id="hera-test-agent", payload={"text": "hello"},
                             request_id=REQUEST_ID)
    return sign_request(envelope, key_id="k1", ikm=IKM)


def _signed_response() -> dict:
    envelope = build_response(envelope_id=1, request_id=REQUEST_ID, decision="allow")
    return sign_response(envelope, session_id=SESSION, key_id="k1", ikm=IKM)


# Finding 1: the depth pre-scan is linear for strings that never close.

@pytest.mark.parametrize("text", [
    "[" + '\\"' * 80000,           # the reproduced case: every quote escaped
    '["' + "a" * 160000,           # one string that never closes
    "[" + '"' * 80001,             # many empty strings, the last one open
    '["' + '\\' * 160001,          # escapes up to a trailing lone backslash
], ids=["escaped-quotes", "one-open-string", "last-quote-open", "trailing-backslash"])
def test_depth_scan_is_linear_on_unterminated_strings(text):
    start = time.perf_counter()
    assert not nesting_depth_exceeds(text)
    assert time.perf_counter() - start < SCAN_BUDGET_S
    assert _refusal(lambda: decode_json(text.encode(), max_bytes=CAP)).reason == \
        "parse.invalid_json"


def test_brackets_after_an_unclosed_quote_are_left_to_the_parser():
    text = '["' + "[" * 100
    assert not nesting_depth_exceeds(text)
    assert _refusal(lambda: decode_json(text.encode(), max_bytes=CAP)).reason == \
        "parse.invalid_json"
    assert nesting_depth_exceeds("[" * 65 + '"' + "]" * 65)


# Findings 2 and 9: an id an error response couldn't carry is not echoed.

@pytest.mark.parametrize("raw_id,reason", [
    ("1e300", "envelope.float_range"),
    ('"\\ud800"', "envelope.lone_surrogate"),
    ("9007199254740993", "envelope.integer_range"),
])
def test_id_outside_the_domain_is_not_echoed(raw_id, reason):
    text = json.dumps(_request_minimal()).replace('"id": "t01-req-0001"', '"id": ' + raw_id)
    refusal = _refusal(lambda: parse_request(text.encode(), max_bytes=CAP))
    assert (refusal.reason, refusal.reply_id) == (reason, None)
    assert build_error_response(refusal.reason, reply_id=refusal.reply_id) == {
        "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}


def test_a_valid_id_is_still_echoed_with_a_domain_failure_elsewhere():
    envelope = _request_minimal()
    envelope["params"]["payload"]["n"] = 2**53
    refusal = _refusal(lambda: parse_request(json.dumps(envelope).encode(), max_bytes=CAP))
    assert (refusal.reason, refusal.reply_id) == ("params.integer_range", "t01-req-0001")
    assert build_error_response(refusal.reason, reply_id=refusal.reply_id)["id"] == "t01-req-0001"


def test_a_large_id_is_echoed_without_a_size_cap():
    envelope = _request_minimal()
    envelope["id"] = "x" * 100_000  # bounded by the caller's max_bytes, not here
    envelope["params"]["timestamp"] = "not-a-time"
    refusal = _refusal(lambda: parse_request(json.dumps(envelope).encode(), max_bytes=CAP))
    assert refusal.reply_id == envelope["id"]
    assert build_error_response(refusal.reason, reply_id=refusal.reply_id)["id"] == envelope["id"]


# Finding 3: a domain failure inside the signature object is sig.* (-32004).

@pytest.mark.parametrize("member,value,reason", [
    ("value", "\ud800", "sig.lone_surrogate"),
    ("key_id", 1e300, "sig.float_range"),
    ("key_id", 2**53, "sig.integer_range"),
    ("\udc00", "x", "sig.lone_surrogate"),
    ("value", 5, "sig.malformed_object"),  # the schema failure there, unchanged
])
def test_signature_object_failures_are_sig_for_requests(member, value, reason):
    envelope = _signed_request()
    envelope["params"]["signature"][member] = value
    raw = json.dumps(envelope).encode("ascii")
    refusal = _refusal(lambda: parse_request(raw, max_bytes=CAP))
    assert refusal.reason == reason and wire_code(refusal.reason) == -32004
    assert refusal.reply_id == 1


def test_signature_object_domain_failures_are_sig_for_responses():
    envelope = _signed_response()
    envelope["result"]["signature"]["key_id"] = 2**53
    raw = json.dumps(envelope).encode("ascii")
    assert _refusal(lambda: parse_response(raw, max_bytes=CAP)).reason == "sig.integer_range"
    envelope["result"]["signature"]["key_id"] = "k1"
    envelope["result"]["reasoning"] = "\ud800"
    raw = json.dumps(envelope).encode("ascii")
    assert _refusal(lambda: parse_response(raw, max_bytes=CAP)).reason == "result.lone_surrogate"


# Finding 4: a container reached twice is refused, in bounded time.

def _dag(levels: int) -> dict:
    node = {}
    for _ in range(levels):
        node = {"a": node, "b": node}
    return node


def test_shared_sub_objects_are_refused_quickly():
    dag = _dag(40)  # 2**40 paths before the fix
    start = time.perf_counter()
    assert _refusal(lambda: check_domain(dag)).reason == "domain.shared_container"
    with pytest.raises(CanonicalisationError) as caught:
        canonicalize(dag)
    assert caught.value.reason == "canon.shared_container"
    refusal = _refusal(lambda: build_request(
        envelope_id=1, method="steps/userMessage", session_id=SESSION, agent_id="a",
        payload=dag))
    assert refusal.reason == "internal.build_invalid"
    assert refusal.__cause__.reason == "params.shared_container"
    assert time.perf_counter() - start < SCAN_BUDGET_S
    shared = []
    assert _refusal(lambda: check_domain([shared, shared])).reason == "domain.shared_container"


def test_equal_but_distinct_containers_and_shared_strings_are_accepted():
    text = "abc" * 10
    check_domain([{"k": [1]}, {"k": [1]}, text, text])
    assert canonicalize([[], []]) == b"[[],[]]"


# Finding 5: the signer's own key faults are internal.* (-32603).

@pytest.mark.parametrize("ikm,cause", [
    (bytes(16), "internal.ikm_too_short"),
    (bytearray(32), "internal.ikm_type"),
])
def test_signer_key_faults_are_internal(ikm, cause):
    envelope = _signed_request()
    del envelope["params"]["signature"]
    refusal = _refusal(lambda: sign_request(envelope, key_id="k1", ikm=ikm))
    assert refusal.reason == "internal.sign_key_invalid" and refusal.__cause__.reason == cause
    assert wire_code(refusal.reason) == -32603


def test_response_signer_with_a_bad_session_is_internal():
    envelope = build_response(envelope_id=1, request_id=REQUEST_ID, decision="allow")
    refusal = _refusal(lambda: sign_response(envelope, session_id="nope", key_id="k1", ikm=IKM))
    assert refusal.reason == "internal.sign_key_invalid"
    assert refusal.__cause__.reason == "sig.session_id_invalid"


# Finding 7: no literal byte-order mark anywhere in the package source.

def test_no_literal_bom_in_the_acs_source():
    for path in sorted(ACS_SRC.glob("*.py")):
        assert b"\xef\xbb\xbf" not in path.read_bytes(), path.name
    assert _refusal(lambda: decode_json(b"\xef\xbb\xbf{}", max_bytes=CAP)).reason == \
        "parse.byte_order_mark"
    assert decode_json(b'{"a":"\xef\xbb\xbf"}', max_bytes=CAP) == {"a": chr(0xFEFF)}


# Finding 10: uuid_key's reason follows the value's location.

def test_uuid_key_reason_follows_the_location():
    assert _refusal(lambda: uuid_key("nope", prefix="params")).reason == "params.uuid_format"
    refusal = _refusal(lambda: uuid_key("nope", prefix="result"))
    assert refusal.reason == "result.uuid_format" and wire_code(refusal.reason) == -32603
    with pytest.raises(ValueError):
        uuid_key(SESSION, prefix="sig")
    with pytest.raises(TypeError):
        uuid_key(SESSION)  # the prefix is required
