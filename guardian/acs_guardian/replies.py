# component: acs_guardian
# role: acs_guardian_reply_construction
# consumes: guardian/shared/acs (builders, signing, canonical, errors)
# produces: error_reply, signed_reply, to_wire
# db_role: none

"""Guardian replies (F16-T03), built only from T02 primitives.

Error replies are T02's `build_error_response`: the mapped code and fixed
message, `id` null when the request's id couldn't be determined, never
signed (U-8). T03 adds `data` only for the per-code fields §17.1 names that
carry no request input: `skew_window_ms` on -32006 and `supported_versions`
on -32001 (spec.md:422-423). The internal reason, exception text, key
material and request values never reach the wire.

Result replies are signed with T02's `sign_response` under the session key of
the key_id that verified the request. A key fault on the Guardian's side is
-32603, never SIGNATURE_INVALID (T02 spec §7, Register T02-12).

Wire bytes are the RFC 8785 form (T02 `canonicalize`): UTF-8, no BOM,
deterministic. A verifier recomputes the canonical input anyway (spec.md:290)."""

import logging

from guardian.shared.acs.builders import build_error_response
from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.signing import KeyResolver, sign_response

logger = logging.getLogger(__name__)


def error_reply(reason: str, *, reply_id=None, data: dict | None = None) -> dict:
    logger.warning("ACS request refused: %s", reason)
    reply = build_error_response(reason, reply_id=reply_id)
    if data:
        reply["error"] = {**reply["error"], "data": data}
    return reply


def signed_reply(response: dict, *, session_id: str, key_id: str,
                 resolver: KeyResolver) -> dict:
    """A signed copy of an unsigned result response, or AcsError(internal.*)."""
    try:
        ikm = resolver(key_id)
    except Exception as exc:  # the Guardian's own key store: -32603, cause kept
        raise AcsError("internal.key_resolution_failed") from exc
    return sign_response(response, session_id=session_id, key_id=key_id, ikm=ikm)


def to_wire(reply: dict) -> bytes:
    return canonicalize(reply)
