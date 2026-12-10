# component: p4_security_test_suite
# role: acs_t02_identifier_timestamp_builder_gate
# consumes: guardian/shared/acs/identifiers.py, guardian/shared/acs/builders.py
# produces: pytest_results
# db_role: none

"""F16-T02: UUID and timestamp syntax (spec §6; T02-3, T02-8, OI-10, OI-11)
and the envelope builders (spec §5)."""

from datetime import datetime, timedelta, timezone

import pytest

from guardian.shared.acs.builders import build_error_response, build_request, build_response
from guardian.shared.acs.envelope import check_envelope
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.identifiers import (
    format_timestamp,
    is_uuid,
    new_request_id,
    parse_timestamp,
    session_uuid_bytes,
    uuid_key,
)

U = "0f8e2d9c-3b4a-4c5d-8e6f-7a8b9c0d1e2f"
SESSION = "01234567-89ab-4def-8123-456789abcdef"


@pytest.mark.parametrize("value", [U, U.upper(), "0F8e2D9c-3b4A-4c5d-8E6f-7a8b9c0d1e2F",
                                   "00000000-0000-0000-0000-000000000000"])
def test_accepted_uuid_forms(value):
    assert is_uuid(value)


@pytest.mark.parametrize("value", [
    "{" + U + "}", "urn:uuid:" + U, U.replace("-", ""), U + "\n", " " + U, U[:-1],
    U[:-1] + "g", U.replace("0", "٠"), U.replace("-", "‐"), b"x", None, 1,
])
def test_refused_uuid_forms(value):
    assert not is_uuid(value)


def test_uuid_comparison_form_and_reserved_sessions():
    assert uuid_key(U.upper(), prefix="params") == uuid_key(U, prefix="result") == U
    assert len(session_uuid_bytes(SESSION.upper())) == 16
    for reserved in ("00000000-0000-0000-0000-000000000000",
                     "FFFFFFFF-ffff-FFFF-ffff-FFFFFFFFFFFF"):
        with pytest.raises(AcsError):
            session_uuid_bytes(reserved)
    with pytest.raises(AcsError):
        uuid_key("nope", prefix="params")
    generated = new_request_id()
    assert is_uuid(generated) and generated == generated.lower() and generated[14] == "4"


UTC = timezone.utc


@pytest.mark.parametrize("text,expected", [
    ("2026-10-16T09:00:00Z", datetime(2026, 10, 16, 9, tzinfo=UTC)),
    ("2026-10-16t09:00:00z", datetime(2026, 10, 16, 9, tzinfo=UTC)),
    ("2026-10-16T10:30:00+01:30", datetime(2026, 10, 16, 9, tzinfo=UTC)),
    ("2026-10-16T08:00:00-01:00", datetime(2026, 10, 16, 9, tzinfo=UTC)),
    ("2026-10-16T09:00:00.1Z", datetime(2026, 10, 16, 9, 0, 0, 100000, tzinfo=UTC)),
    ("2026-10-16T09:00:00.123456789Z", datetime(2026, 10, 16, 9, 0, 0, 123456, tzinfo=UTC)),
    ("2028-02-29T00:00:00Z", datetime(2028, 2, 29, tzinfo=UTC)),
    ("2026-10-16T23:59:59+23:59", datetime(2026, 10, 16, 0, 0, 59, tzinfo=UTC)),
])
def test_accepted_timestamps(text, expected):
    assert parse_timestamp(text) == expected


@pytest.mark.parametrize("text", [
    "2026-10-16 09:00:00Z", "2026-10-16T09:00:00", "2026-10-16", "2026-W42-5T09:00:00Z",
    "2026-289T09:00:00Z", "2026-10-16T09:00Z", "2026-10-16T09:00:60Z", "2026-10-16T24:00:00Z",
    "2026-10-16T09:60:00Z", "2027-02-29T00:00:00Z", "2026-13-01T00:00:00Z",
    "2026-10-16T09:00:00.Z", "2026-10-16T09:00:00.1234567890Z", "2026-10-16T09:00:00+24:00",
    "2026-10-16T09:00:00+01:60", "2026-10-16T09:00:00+0100", "0000-01-01T00:00:00Z",
    "9999-12-31T23:59:59-01:00", "2026-10-16T09:00:00Z\n", "٢026-10-16T09:00:00Z", 1,
])
def test_refused_timestamps(text):
    with pytest.raises(AcsError) as caught:
        parse_timestamp(text)
    assert caught.value.reason == "params.timestamp_format"


def test_format_timestamp():
    moment = datetime(2026, 10, 16, 10, 0, 0, 123999, tzinfo=timezone(timedelta(hours=1)))
    assert format_timestamp(moment) == "2026-10-16T09:00:00.123Z"
    assert parse_timestamp(format_timestamp(moment)) == datetime(2026, 10, 16, 9, 0, 0, 123000,
                                                                  tzinfo=UTC)
    with pytest.raises(ValueError):
        format_timestamp(datetime(2026, 10, 16))


def test_build_request_is_valid_lowercase_and_has_no_unknown_members():
    request = build_request(envelope_id=7, method="steps/userMessage", session_id=SESSION.upper(),
                            agent_id="hera", payload={"text": "hi"}, request_id=U.upper(),
                            timestamp=datetime(2026, 10, 16, 9, tzinfo=UTC),
                            nonce="n" * 16, metadata={"turn_id": "t1"})
    params = request["params"]
    assert params["request_id"] == U and params["metadata"]["session_id"] == SESSION
    assert params["timestamp"] == "2026-10-16T09:00:00.000Z"
    assert set(request) == {"jsonrpc", "method", "id", "params"}
    assert check_envelope(request, "request").unknown_members == ()
    generated = build_request(envelope_id="a", method="system/ping", session_id=SESSION,
                              agent_id="hera", payload={})
    assert is_uuid(generated["params"]["request_id"])
    parse_timestamp(generated["params"]["timestamp"])


@pytest.mark.parametrize("kwargs", [
    {"method": "tools/call"}, {"session_id": "sess-1"},
    {"session_id": "00000000-0000-0000-0000-000000000000"}, {"request_id": "x"},
    {"metadata": {"x_unknown": 1}}, {"metadata": {"session_id": U}}, {"envelope_id": None},
    {"payload": {"n": 2**53}}, {"nonce": "short"},
])
def test_build_request_refuses_invalid_output(kwargs):
    base = dict(envelope_id=1, method="steps/userMessage", session_id=SESSION,
                agent_id="hera", payload={})
    with pytest.raises(AcsError) as caught:
        build_request(**{**base, **kwargs})
    assert caught.value.reason == "internal.build_invalid"


def test_build_response_and_error_response():
    response = build_response(envelope_id=7, request_id=U.upper(), decision="deny",
                              reasoning="no", extra={"reason_codes": ["x"]})
    assert response["result"]["request_id"] == U and response["result"]["type"] == "final"
    check_envelope(response, "response")
    for bad in ({"decision": "defer"}, {"extra": {"type": "progress"}},
                {"extra": {"x_unknown": 1}}, {"envelope_id": None}):
        args = dict(envelope_id=7, request_id=U, decision="allow")
        with pytest.raises(AcsError):
            build_response(**{**args, **bad})
    error = build_error_response("params.timestamp_format", reply_id="r1")
    assert error == {"jsonrpc": "2.0", "id": "r1",
                     "error": {"code": -32602, "message": "Invalid params"}}
    assert build_error_response("parse.invalid_json")["id"] is None
