# component: acs_guardian
# role: acs_guardian_system_ping
# consumes: guardian/shared/acs (envelope, schemas, builders, identifiers)
# produces: PING_METHOD, is_ping, ping_reply
# db_role: none

"""system/ping (F16-T03; C-45, FC11 server side; spec.md:354-371).

The Guardian always answers `decision: "allow"` with the payload
`{status: "ok", echo?, server_timestamp}`, regardless of policy, signature or
session state:
- **No signature is required or read.** The `params.signature` member is
  removed before T02's envelope check, so a missing, malformed or wrong
  signature (or an unknown key_id, or a key store that is down) changes
  nothing. That is the point: liveness survives key-resolution failures.
- **No session, version, skew or replay check**, so no ACS-specific code
  (-32000 to -32099) can come back (spec.md:428). Only JSON-RPC's own codes
  can: bytes that don't parse (-32700), a request that isn't one (-32600),
  or params or a payload that fail the pinned schemas (-32602). A fault on
  the Guardian's side after the request is read (a naive clock, say) is
  -32603 with the ping's own id, so the client can match it to its probe.
- **No state change.** No ContextEntry, no chain_hash, and its request_id
  isn't recorded, so a ping can't make a later hook a replay.
- **The reply is unsigned** (decomposition §E T03: "unsigned"): signing
  needs a session key, which a ping must not depend on. A ping proves
  nothing about enforcement (spec.md:369; AD-2 constraint 6), so the client
  never treats it as a decision (T06)."""

from datetime import datetime

from guardian.shared.acs.builders import build_response
from guardian.shared.acs.envelope import check_envelope
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.identifiers import format_timestamp
from guardian.shared.acs.schemas import validate_payload

PING_METHOD = "system/ping"


def is_ping(value) -> bool:
    return type(value) is dict and value.get("method") == PING_METHOD


def _without_signature(value: dict) -> dict:
    params = value.get("params")
    if type(params) is not dict or "signature" not in params:
        return value
    return {**value, "params": {k: v for k, v in params.items() if k != "signature"}}


def ping_reply(value: dict, *, now: datetime) -> dict:
    """The unsigned allow reply for a decoded ping, or AcsError with a
    JSON-RPC (never an ACS-specific) reason."""
    request = check_envelope(_without_signature(value), "request").validated
    payload = request["params"]["payload"]
    try:
        validate_payload("hooks/system-ping.json", payload)
        answer = {"status": "ok", "server_timestamp": format_timestamp(now)}
        if "echo" in payload:
            answer["echo"] = payload["echo"]
        return build_response(envelope_id=request["id"],
                              request_id=request["params"]["request_id"],
                              decision="allow", extra={"payload": answer})
    except AcsError as exc:  # payload.schema or internal.build_invalid, with the id
        raise AcsError(exc.reason, reply_id=request["id"]) from exc
    except Exception as exc:  # e.g. a naive clock: still answer the probe's id (finding 7)
        raise AcsError("internal.ping_failed", reply_id=request["id"]) from exc
