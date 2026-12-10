# component: p4_security_test_suite
# role: acs_t02_parser_and_u9_gate
# consumes: guardian/shared/acs (strict_json, envelope), tests/fixtures/acs/v0.1.0/envelopes
# produces: pytest_results
# db_role: none

"""F16-T02: strict decoding (spec §3 P1-P7), U-9 (§5, T02-1) and the
location of envelope failures (§10, OI-1). The T01 fixtures are reused
unchanged: the two *-unknown-top-level-member fixtures stay schema-invalid
(the T01 test asserts it) and parse here."""

import copy
import json
import logging
from pathlib import Path

import pytest

from guardian.shared.acs.envelope import check_envelope, parse_request, parse_response
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.schemas import validator
from guardian.shared.acs.strict_json import decode_json

REPO = Path(__file__).resolve().parents[3]
ENVELOPES = REPO / "tests" / "fixtures" / "acs" / "v0.1.0" / "envelopes"
CAP = 1 << 20


def _fixture(name: str) -> dict:
    folder = "valid" if (ENVELOPES / "valid" / f"{name}.json").exists() else "invalid"
    return json.loads((ENVELOPES / folder / f"{name}.json").read_bytes())


def _raw(value) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def _reason(raw: bytes, kind: str = "request") -> str:
    parse = parse_request if kind == "request" else parse_response
    with pytest.raises(AcsError) as caught:
        parse(raw, max_bytes=CAP)
    return caught.value.reason


@pytest.mark.parametrize("raw,reason", [
    ('{"a":1}'.encode("utf-16"), "parse.invalid_utf8"),
    # Valid UTF-8 (ASCII plus NULs), so never auto-detected as UTF-32: invalid JSON.
    ('{"a":1}'.encode("utf-32-le"), "parse.invalid_json"),
    (b'{"a":"\xed\xa0\x80"}', "parse.invalid_utf8"),   # an encoded surrogate
    (b'{"a":"\xc0\xaf"}', "parse.invalid_utf8"),       # an overlong form
    (b"\xef\xbb\xbf{}", "parse.byte_order_mark"),
    (b'{"a":1,"a":2}', "parse.duplicate_member"),
    (b'{"a":1,"\\u0061":2}', "parse.duplicate_member"),
    (b'{"a":NaN}', "parse.non_finite_number"),
    (b'{"a":Infinity}', "parse.non_finite_number"),
    (b'{"a":-Infinity}', "parse.non_finite_number"),
    (b'{"a":1e400}', "parse.non_finite_number"),
    (b'{"a":-1e400}', "parse.non_finite_number"),
    (b'{"a":' + b"9" * 5000 + b"}", "parse.integer_digit_limit"),
    (b'{"a":"x\x01"}', "parse.invalid_json"),
    (b'{"a":1', "parse.invalid_json"),
    (b"", "parse.invalid_json"),
])
def test_strict_decoding_refusals(raw, reason):
    with pytest.raises(AcsError) as caught:
        decode_json(raw, max_bytes=CAP)
    assert caught.value.reason == reason


def test_size_cap_is_checked_before_decoding():
    with pytest.raises(AcsError) as caught:
        decode_json(b"\xff" * 11, max_bytes=10)
    assert caught.value.reason == "parse.too_large"
    assert decode_json(b"[1]", max_bytes=3) == [1]
    with pytest.raises(TypeError):
        decode_json(bytearray(b"{}"), max_bytes=10)
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            decode_json(b"{}", max_bytes=bad)


def test_depth_64_accepted_65_refused_and_brackets_in_strings_ignored():
    assert decode_json(b"[" * 64 + b"]" * 64, max_bytes=CAP) is not None
    for raw in (b"[" * 65 + b"]" * 65, b"[" * 200000):
        with pytest.raises(AcsError) as caught:
            decode_json(raw, max_bytes=CAP)
        assert caught.value.reason == "parse.too_deep"
    text = '["' + "[" * 100 + '\\"' + "{" * 100 + '"]'
    assert decode_json(text.encode(), max_bytes=CAP) == ["[" * 100 + '"' + "{" * 100]


def test_recursion_error_backstop(monkeypatch):
    from guardian.shared.acs import strict_json
    monkeypatch.setattr(strict_json, "nesting_depth_exceeds", lambda text: False)
    with pytest.raises(AcsError) as caught:
        decode_json(b"[" * 100000 + b"]" * 100000, max_bytes=1 << 21)
    assert caught.value.reason == "parse.too_deep"


def test_underflow_and_exponent_tokens_are_accepted():
    assert decode_json(b"[1e-400, 1e3, 1.0]", max_bytes=CAP) == [0.0, 1000.0, 1.0]


@pytest.mark.parametrize("raw,reason", [
    (b"[]", "envelope.batch"),
    (b'[{"jsonrpc":"2.0"}]', "envelope.batch"),
    (b'"x"', "envelope.not_object"),
    (b"null", "envelope.not_object"),
])
def test_top_level_shape(raw, reason):
    assert _reason(raw) == reason


def _with(base: str, path: tuple, value):
    envelope = _fixture(base)
    node = envelope
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return envelope


@pytest.mark.parametrize("path,value,reason", [
    (("params", "payload", "n"), 2**53, "params.integer_range"),
    (("params", "payload", "n"), -(2**53), "params.integer_range"),
    (("params", "payload", "n"), 1e16, "params.float_range"),
    (("params", "payload", "\ud800"), 1, "params.lone_surrogate"),
    (("params", "payload", "s"), "\udfff", "params.lone_surrogate"),
    (("id",), 2**53, "envelope.integer_range"),
    (("x_unknown",), "\ud83d", "envelope.lone_surrogate"),
])
def test_domain_failures_are_located(path, value, reason):
    raw = json.dumps(_with("request-minimal", path, value)).encode("ascii")  # \u escapes
    assert _reason(raw) == reason


def test_domain_limits_accepted_and_valid_surrogate_pair():
    envelope = _with("request-minimal", ("params", "payload", "n"), [2**53 - 1, -(2**53 - 1)])
    envelope["params"]["payload"]["s"] = "\U0001f602"
    parsed = parse_request(json.dumps(envelope).encode("ascii"), max_bytes=CAP)
    assert parsed.validated["params"]["payload"]["s"] == "\U0001f602"


@pytest.mark.parametrize("fixture,reason", [
    ("request-missing-params", "envelope.schema"),
    ("request-wrong-jsonrpc", "envelope.schema"),
    ("request-method-outside-namespaces", "envelope.schema"),
    ("request-id-null", "envelope.schema"),
    ("request-bad-acs-version", "params.schema"),
    ("request-metadata-missing-session-id", "params.schema"),
    ("request-nonce-too-short", "params.schema"),
    ("request-payload-not-object", "params.schema"),
    ("request-signature-unknown-algorithm", "sig.unsupported_algorithm"),
    ("request-signature-missing-key-id", "sig.malformed_object"),
])
def test_request_schema_failures_map_by_location(fixture, reason):
    assert _reason(_raw(_fixture(fixture))) == reason


def test_outermost_schema_failure_wins():
    envelope = _with("request-full-signed", ("params", "signature", "algorithm"), "none")
    envelope["params"]["acs_version"] = "0.1"
    assert _reason(_raw(envelope)) == "params.schema"
    envelope["jsonrpc"] = "1.0"
    assert _reason(_raw(envelope)) == "envelope.schema"


@pytest.mark.parametrize("fixture", [
    "response-result-and-error", "response-neither-result-nor-error",
    "response-unknown-decision", "response-chain-hash-uppercase",
    "response-signature-unknown-algorithm",
])
def test_invalid_response_fixtures_are_refused(fixture):
    assert _reason(_raw(_fixture(fixture)), "response").split(".")[0] in (
        "envelope", "result", "sig")


@pytest.mark.parametrize("kind", ["request", "response"])
def test_u9_unknown_top_level_member_parses_logs_name_and_strips_copy(kind, caplog):
    fixture = _fixture(f"{kind}-unknown-top-level-member")
    schema = validator(f"{kind}-envelope.json")
    assert not schema.is_valid(fixture)  # T01's outcome stands
    raw = _raw(fixture)
    with caplog.at_level(logging.WARNING, logger="guardian.shared.acs.unknown_members"):
        parsed = (parse_request if kind == "request" else parse_response)(raw, max_bytes=CAP)
    assert parsed.unknown_members == ("x_t01_unknown",)
    assert parsed.envelope == fixture
    assert "x_t01_unknown" not in parsed.validated
    assert schema.is_valid(parsed.validated)
    assert '"x_t01_unknown"' in caplog.text and "True" not in caplog.text


def test_u9_logs_names_only_escaped_capped_and_counted(caplog):
    envelope = _fixture("request-minimal")
    secret = "SENTINEL-VALUE-1234"
    names = ["x_\\quote\"", "x_é\U0001f602\x7f", "y" * 80] + [f"z{i}" for i in range(20)]
    for name in names:
        envelope[name] = secret
    with caplog.at_level(logging.WARNING, logger="guardian.shared.acs.unknown_members"):
        parsed = parse_request(_raw(envelope), max_bytes=CAP)
    assert parsed.unknown_members == tuple(names)
    text = caplog.text
    assert secret not in text
    assert '"x_\\u005cquote\\u0022"' in text
    assert '"x_\\u00e9\\U0001f602\\u007f"' in text
    assert '"' + "y" * 64 + '...[truncated]"' in text
    assert "23 unknown" in text and "(+7 more)" in text and '"z12"' in text
    assert '"z13"' not in text
    assert text.isascii()


def test_top_level_acs_version_is_an_unknown_member():
    envelope = _fixture("request-minimal")
    envelope["acs_version"] = "0.1.0"
    parsed = parse_request(_raw(envelope), max_bytes=CAP)
    assert parsed.unknown_members == ("acs_version",)
    del envelope["params"]["acs_version"]
    assert _reason(_raw(envelope)) == "params.schema"  # the prose-only form fails


def test_nested_unknown_members_are_retained_and_not_logged(caplog):
    fixture = _fixture("request-unknown-nested-fields")
    with caplog.at_level(logging.WARNING, logger="guardian.shared.acs.unknown_members"):
        parsed = parse_request(_raw(fixture), max_bytes=CAP)
    assert parsed.unknown_members == ()
    assert parsed.validated == fixture == parsed.envelope
    assert parsed.envelope["params"]["signature"]["x_t01_unknown"] == "ignored"
    assert caplog.text == ""


@pytest.mark.parametrize("path,value,reason", [
    (("params", "request_id"), "not-a-uuid", "params.request_id_format"),
    (("params", "request_id"), "{00000000-0000-4000-8000-000000000001}",
     "params.request_id_format"),
    (("params", "timestamp"), "2026-10-16 09:00:00Z", "params.timestamp_format"),
    (("params", "metadata", "session_id"), "sess-1", "params.session_id_format"),
    (("params", "metadata", "session_id"), "00000000-0000-0000-0000-000000000000",
     "params.session_id_reserved"),
    (("params", "metadata", "session_id"), "FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF",
     "params.session_id_reserved"),
])
def test_identifier_failures_and_reply_id(path, value, reason):
    with pytest.raises(AcsError) as caught:
        parse_request(_raw(_with("request-minimal", path, value)), max_bytes=CAP)
    assert caught.value.reason == reason
    assert caught.value.reply_id == "t01-req-0001"


def test_format_not_asserted_fixture_is_refused_by_t02():
    assert _reason(_raw(_fixture("request-format-not-asserted"))).startswith("params.")


def test_response_request_id_format_and_error_responses():
    bad = _with("response-allow-minimal", ("result", "request_id"), "nope")
    assert _reason(_raw(bad), "response") == "result.request_id_format"
    parsed = parse_response(_raw(_fixture("response-error-null-id")), max_bytes=CAP)
    assert parsed.is_error_response


def test_reply_id_is_none_when_undeterminable():
    for raw in (b"{", b"[]", b'{"id": true}'):
        with pytest.raises(AcsError) as caught:
            parse_request(raw, max_bytes=CAP)
        assert caught.value.reply_id is None


def test_check_envelope_does_not_mutate_the_input():
    fixture = _fixture("request-unknown-top-level-member")
    original = copy.deepcopy(fixture)
    parsed = check_envelope(fixture, "request")
    assert fixture == original and parsed.envelope is fixture
    # A shallow copy (review fix 6): the members are shared, both read-only.
    assert parsed.validated is not fixture
    assert parsed.validated["params"] is fixture["params"]
