# component: acs_guardian
# role: acs_guardian_request_integrity_checks
# consumes: guardian/shared/acs (signing, identifiers)
# produces: KeyBinding, verified_key_id, check_skew
# db_role: none

"""Integrity checks on a schema-valid request (F16-T03; C-37, C-41).

**Signature (C-41, FC9).** T02's `verify_request` is the only verifier. Only
VERIFIED passes: ABSENT is `sig.missing` (-32004, "a required signature is
missing", spec.md:423); INVALID keeps T02's reason, so an unknown key_id is
`sig.unknown_key_id` (-32004) and a key-store or IKM fault is `internal.*`
(-32603, Register T02-12). The resolver's exception (`Verification.cause`)
is logged here by type only and never reaches the wire.

**Session-to-key binding (T02 spec §7, review 2 fix 1).** T02 verifies with
whatever key the resolver returns for the envelope's key_id. Before
accepting VERIFIED, the Guardian asks the caller-supplied `KeyBinding` which
key_id the request's session may use, and refuses any other:
`sig.key_not_bound` (-32004), the same as a signature that doesn't verify.
A binding that raises KeyError means the session has no key, so nothing
verifies for it (`sig.key_not_bound`); any other exception is the Guardian's
own fault (`internal.key_binding_failed`, -32603). T12 provides the real
binding, rotation and revocation; T03 ships none (no default binding).

**Skew (C-37, FC10).** A timestamp further than `skew_window_ms` from the
Guardian's clock, either way, is `skew.out_of_window` (-32006). The boundary
itself is inside (spec.md:317: "more than ... in the past or future")."""

import logging
from datetime import datetime, timedelta
from typing import Callable

from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.identifiers import parse_timestamp
from guardian.shared.acs.signing import KeyResolver, Outcome, verify_request

logger = logging.getLogger(__name__)
# session_id (lowercase) -> the key_id bound to that session; KeyError if none.
KeyBinding = Callable[[str], str]


def verified_key_id(envelope: dict, session_id: str, *, resolver: KeyResolver,
                    binding: KeyBinding) -> str:
    """The key_id that verified the request and is bound to its session."""
    verification = verify_request(envelope, resolver=resolver)
    if verification.outcome is Outcome.ABSENT:
        raise AcsError("sig.missing")
    if not verification.verified:
        if verification.cause is not None:
            logger.warning("ACS key resolution failed (%s): %s", verification.reason,
                           type(verification.cause).__name__)
        raise AcsError(verification.reason or "internal.verification_failed")
    try:
        bound = binding(session_id)
    except KeyError:
        raise AcsError("sig.key_not_bound") from None
    except Exception as exc:
        logger.warning("ACS key binding failed: %s", type(exc).__name__)
        raise AcsError("internal.key_binding_failed") from exc
    if type(bound) is not str:  # a binding bug, not the request's fault
        raise AcsError("internal.key_binding_failed")
    if bound != verification.key_id:
        raise AcsError("sig.key_not_bound")
    return verification.key_id


def check_skew(timestamp: str, *, now: datetime, window_ms: int) -> None:
    moment = parse_timestamp(timestamp)  # already format-checked by the parser
    if abs(now - moment) > timedelta(milliseconds=window_ms):
        raise AcsError("skew.out_of_window")
