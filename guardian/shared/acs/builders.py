# component: shared_acs
# role: acs_envelope_builders
# consumes: none
# produces: build_request, build_response, build_error_response
# db_role: none

"""Envelope builders (T02 spec §5). They emit only schema-defined members
(never an unknown top-level member, never a top-level acs_version), lowercase
UUIDs and YYYY-MM-DDTHH:MM:SS.sssZ timestamps, and check their own output
with the same validation a receiver applies before returning it. A failed
self-check, a malformed UUID or a timestamp that isn't an aware datetime
raises AcsError("internal.build_invalid"), chained to the cause when there is
one (review 2 fix 4: a naive or non-datetime timestamp was a bare error).

Signing is separate (signing.py): builders return unsigned envelopes. An
error response is never signed (U-8) and carries no `data` (OI-24)."""

from datetime import datetime, timezone

from guardian.shared.acs.envelope import check_envelope
from guardian.shared.acs.errors import AcsError, wire_error
from guardian.shared.acs.identifiers import format_timestamp, new_request_id, uuid_key
from guardian.shared.acs.schemas import metadata_members, result_members

ACS_VERSION = "0.1.0"
_RESULT_FIXED = frozenset({"type", "acs_version", "request_id", "decision", "signature"})


def _self_checked(envelope: dict, kind: str) -> dict:
    try:
        check_envelope(envelope, kind)
    except AcsError as exc:
        raise AcsError("internal.build_invalid") from exc
    return envelope


def _lower_uuid(value: str, prefix: str) -> str:
    try:
        return uuid_key(value, prefix=prefix)
    except AcsError as exc:
        raise AcsError("internal.build_invalid") from exc


def _timestamp(moment) -> str:
    if moment is None:
        moment = datetime.now(timezone.utc)
    if not isinstance(moment, datetime):
        raise AcsError("internal.build_invalid")
    try:
        return format_timestamp(moment)  # naive, or out of range once in UTC
    except (ValueError, OverflowError) as exc:
        raise AcsError("internal.build_invalid") from exc


def build_request(*, envelope_id, method: str, session_id: str, agent_id: str,
                  payload: dict, request_id: str | None = None,
                  timestamp: datetime | None = None, nonce: str | None = None,
                  tenant_id: str | None = None, metadata: dict | None = None) -> dict:
    """An unsigned request. `metadata` may add other schema-defined Metadata
    members (agent_name, turn_id, ...); unknown names are refused."""
    extra = dict(metadata or {})
    if not set(extra) <= metadata_members() - {"agent_id", "session_id"}:
        raise AcsError("internal.build_invalid")
    params = {
        "acs_version": ACS_VERSION,
        "request_id": (_lower_uuid(request_id, "params") if request_id is not None
                       else new_request_id()),
        "timestamp": _timestamp(timestamp),
        "metadata": {"agent_id": agent_id, "session_id": _lower_uuid(session_id, "params"),
                     **extra},
        "payload": payload,
    }
    if nonce is not None:
        params["nonce"] = nonce
    if tenant_id is not None:
        params["tenant_id"] = tenant_id
    envelope = {"jsonrpc": "2.0", "method": method, "id": envelope_id, "params": params}
    return _self_checked(envelope, "request")


def build_response(*, envelope_id, request_id: str, decision: str,
                   reasoning: str | None = None, extra: dict | None = None) -> dict:
    """An unsigned `type: final` response (the only type v0.1 emits). `extra`
    may add other schema-defined AcsResult members (reason_codes, chain_hash,
    modifications, ...); unknown names are refused."""
    members = dict(extra or {})
    if not set(members) <= result_members() - _RESULT_FIXED - {"reasoning"}:
        raise AcsError("internal.build_invalid")
    result = {"type": "final", "acs_version": ACS_VERSION,
              "request_id": _lower_uuid(request_id, "result"), "decision": decision}
    if reasoning is not None:
        result["reasoning"] = reasoning
    result.update(members)
    envelope = {"jsonrpc": "2.0", "id": envelope_id, "result": result}
    return _self_checked(envelope, "response")


def build_error_response(reason: str, *, reply_id=None) -> dict:
    """A JSON-RPC error response for an internal reason: the mapped code and
    fixed message only. `reply_id` is null when the request id is unknown."""
    envelope = {"jsonrpc": "2.0", "id": reply_id, "error": wire_error(reason)}
    return _self_checked(envelope, "response")
