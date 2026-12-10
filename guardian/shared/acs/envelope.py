# component: shared_acs
# role: acs_envelope_parsing_and_validation
# consumes: raw_bytes, decoded_envelopes
# produces: ParsedEnvelope, parse_request, parse_response, check_envelope
# db_role: none

"""Envelope parsing and validation (T02 spec §3, §5, §6, §10 check order).

Order: strict decoding (P1-P5, strict_json), the value domain (P6, relabelled
by location), the top-level shape (P7: an array is `envelope.batch`, since a
Guardian without batching must answer -32600), U-9 (unknown top-level
members logged and stripped from a copy), schema validation of that copy,
then explicit identifier and timestamp syntax. Signature verification
(signing.py) and T03's checks come after.

Failure reasons are located: envelope.* (top level), params.* (inside a
request's params), result.* (inside a response's result), sig.* (inside the
signature object, -32004 per OI-1: a domain failure there is sig.<rule>; for
the schema, `algorithm` outside the enum is sig.unsupported_algorithm and
anything else sig.malformed_object). When several schema errors apply, the
outermost wins.

The reply id is echoed only if an error response could carry it: it must
pass the value domain and the response schema, the checks
build_error_response applies. Otherwise it is null. It is worked out only
when a check fails (review 2 fix 8). Its size is bounded by the caller's
max_bytes, not here."""

from dataclasses import dataclass

from guardian.shared.acs.domain import check_domain
from guardian.shared.acs.errors import AcsError, wire_error
from guardian.shared.acs.identifiers import is_reserved_session_id, is_uuid, parse_timestamp
from guardian.shared.acs.schemas import BODY, envelope_schema_name, validator
from guardian.shared.acs.strict_json import decode_json
from guardian.shared.acs.unknown_members import log_unknown_members, unknown_top_level_members


@dataclass(frozen=True)
class ParsedEnvelope:
    """`envelope` is exactly what was received, unknown members included: it is
    what a signature covers. `validated` is a shallow copy without the unknown
    top-level members, schema-valid; protocol processing reads it. The two
    share their member values, so both are read-only: a caller that needs to
    change a nested value copies it first (review 2, finding 5 declined)."""

    kind: str
    envelope: dict
    validated: dict
    unknown_members: tuple

    @property
    def is_error_response(self) -> bool:
        return self.kind == "response" and "error" in self.validated


def parse_request(raw: bytes, *, max_bytes: int) -> ParsedEnvelope:
    return check_envelope(decode_json(raw, max_bytes=max_bytes), "request")


def parse_response(raw: bytes, *, max_bytes: int) -> ParsedEnvelope:
    return check_envelope(decode_json(raw, max_bytes=max_bytes), "response")


def check_envelope(value, kind: str) -> ParsedEnvelope:
    """Validate an already-decoded envelope (also used by the builders)."""
    schema_name = envelope_schema_name(kind)
    try:
        return _checked(value, kind, schema_name)
    except AcsError as exc:
        raise AcsError(exc.reason, reply_id=_reply_id(value), path=exc.path) from None


def _checked(value, kind: str, schema_name: str) -> ParsedEnvelope:
    try:
        check_domain(value)
    except AcsError as exc:
        raise AcsError(_located(kind, exc.path) + exc.reason.removeprefix("domain."),
                       path=exc.path) from None
    if type(value) is list:
        raise AcsError("envelope.batch")
    if type(value) is not dict:
        raise AcsError("envelope.not_object")
    unknown = unknown_top_level_members(value, kind)
    log_unknown_members(kind, unknown)
    validated = {name: member for name, member in value.items() if name not in unknown}
    errors = list(validator(schema_name).iter_errors(validated))
    if errors:
        raise AcsError(_schema_reason(kind, errors))
    _check_identifiers(kind, validated)
    return ParsedEnvelope(kind, value, validated, unknown)


def _reply_id(value):
    """The JSON-RPC id to echo in an error response, or None if it can't be
    determined or an error response couldn't carry it."""
    if type(value) is not dict or type(value.get("id")) not in (str, int, float):
        return None
    candidate = value["id"]
    try:
        check_domain(candidate)
    except AcsError:
        return None
    probe = {"jsonrpc": "2.0", "id": candidate, "error": wire_error("envelope.schema")}
    if not validator(envelope_schema_name("response")).is_valid(probe):
        return None
    return candidate


def _located(kind: str, path: tuple) -> str:
    rank = _rank(kind, path)
    if rank == 2:
        return "sig."
    if rank == 1:
        return "params." if kind == "request" else "result."
    return "envelope."


def _rank(kind: str, path: tuple) -> int:
    if not path or path[0] != BODY[kind]:
        return 0
    return 2 if len(path) > 1 and path[1] == "signature" else 1


def _schema_reason(kind: str, errors: list) -> str:
    def order(error):
        path = tuple(error.absolute_path)
        return _rank(kind, path), len(path), [str(p) for p in path], str(error.validator)

    first = min(errors, key=order)
    path = tuple(first.absolute_path)
    rank = _rank(kind, path)
    if rank == 0:
        return "envelope.schema"
    if rank == 1:
        return _located(kind, path) + "schema"
    if path[2:] == ("algorithm",) and first.validator == "enum":
        return "sig.unsupported_algorithm"
    return "sig.malformed_object"


def _check_identifiers(kind: str, envelope: dict) -> None:
    if kind == "request":
        params = envelope["params"]
        if not is_uuid(params["request_id"]):
            raise AcsError("params.request_id_format")
        parse_timestamp(params["timestamp"])  # raises params.timestamp_format
        session_id = params["metadata"]["session_id"]
        if not is_uuid(session_id):
            raise AcsError("params.session_id_format")
        if is_reserved_session_id(session_id):
            raise AcsError("params.session_id_reserved")
    elif "result" in envelope and not is_uuid(envelope["result"]["request_id"]):
        raise AcsError("result.request_id_format")
