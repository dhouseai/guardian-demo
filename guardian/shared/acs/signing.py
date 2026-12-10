# component: shared_acs
# role: acs_hmac_signing_and_verification
# consumes: envelopes, key_resolver
# produces: Outcome, Verification, sign_request, sign_response, verify_request, verify_response
# db_role: none

"""HMAC-SHA256 envelope signatures (T02 spec §7, §8; pinned §10, spec.md:290).

The signature object sits at params.signature (request) or result.signature
(response). The signed input is the RFC 8785 form of the whole envelope with
only that member removed: jsonrpc, method, the JSON-RPC id, every unknown
member (a top-level member named "signature" too, OI-3) stay covered.
Members inside the signature object, key_id included, leave with it and are
not authenticated; only algorithm, value and key_id are read.

Only "HMAC-SHA256" is accepted; the schema's nine other algorithms are
refused. The tag is standard padded Base64 of 32 bytes, decoded strictly and
re-encoded to refuse non-canonical forms, compared with hmac.compare_digest.

Outcomes: VERIFIED is the only success, and carries the key_id whose key
verified the tag; T02 doesn't check that key_id belongs to the session, so
the caller must (T03, T12) before accepting it. ABSENT (no signature member)
is for the caller to judge (T03: system/ping is unsigned; otherwise -32004;
T07 for responses). An error response is NOT_VERIFIED_ERROR_RESPONSE: it can
deny, never allow; one that also has a result is INVALID. INVALID carries a
sig.* reason (the envelope's fault, -32004) or an internal.* one (the
verifier's key store or its IKM, -32603), with the original exception as
`cause`, for server-side diagnosis only. A request is verified with the key
of its own params.metadata.session_id; a response carries none, so the
caller supplies the session's id (OI-19). The resolver maps key_id to IKM
bytes and must raise KeyError only for an unknown key_id: any other
exception is a resolution failure. On the signing side a bad IKM or
session_id is the signer's own fault: internal.sign_key_invalid (-32603),
chained to the cause, never sig.*."""

import base64
import binascii
import enum
import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Callable

from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.kdf import derive_session_key, session_info
from guardian.shared.acs.schemas import BODY

ALGORITHM = "HMAC-SHA256"
TAG_BYTES = 32
KeyResolver = Callable[[str], bytes]


class Outcome(enum.Enum):
    VERIFIED = "verified"
    ABSENT = "absent"
    NOT_VERIFIED_ERROR_RESPONSE = "not_verified_error_response"
    INVALID = "invalid"


@dataclass(frozen=True)
class Verification:
    """`key_id` is set only when VERIFIED. `cause` is the exception the
    resolver raised, if any. It is never sent to a peer and is left out of
    repr(), so a log of the Verification doesn't carry it."""

    outcome: Outcome
    reason: str | None = None
    key_id: str | None = None
    cause: BaseException | None = field(default=None, repr=False, compare=False)

    @property
    def verified(self) -> bool:
        return self.outcome is Outcome.VERIFIED


def signed_input(envelope: dict, kind: str) -> bytes:
    """Canonical bytes of the envelope without its schema signature member."""
    body = BODY[kind]
    unsigned = dict(envelope)
    unsigned[body] = {k: v for k, v in envelope[body].items() if k != "signature"}
    return canonicalize(unsigned)


def _tag(key: bytes, envelope: dict, kind: str) -> bytes:
    return hmac.new(key, signed_input(envelope, kind), hashlib.sha256).digest()


def _session_id_of(request):
    """A request's params.metadata.session_id, or None if it has none."""
    params = request.get("params") if type(request) is dict else None
    metadata = params.get("metadata") if type(params) is dict else None
    return metadata.get("session_id") if type(metadata) is dict else None


def _sign(envelope: dict, kind: str, session_id, key_id: str, ikm: bytes) -> dict:
    body = BODY[kind]
    if type(envelope.get(body)) is not dict or "signature" in envelope[body]:
        raise AcsError("internal.sign_refused")
    if type(key_id) is not str or not key_id:
        raise AcsError("internal.sign_refused")
    try:
        key = derive_session_key(ikm, session_id)
    except AcsError as exc:  # the signer's own key or session: never a sig.* (-32004)
        raise AcsError("internal.sign_key_invalid") from exc
    tag = _tag(key, envelope, kind)
    signed = dict(envelope)
    signed[body] = {**envelope[body], "signature": {
        "algorithm": ALGORITHM, "value": base64.b64encode(tag).decode("ascii"), "key_id": key_id}}
    return signed


def sign_request(envelope: dict, *, key_id: str, ikm: bytes) -> dict:
    """A signed copy of an unsigned request (its own session_id's key)."""
    return _sign(envelope, "request", _session_id_of(envelope), key_id, ikm)


def sign_response(envelope: dict, *, session_id: str, key_id: str, ikm: bytes) -> dict:
    """A signed copy of an unsigned result response. Error responses are never signed."""
    if "error" in envelope:
        raise AcsError("internal.sign_refused")
    return _sign(envelope, "response", session_id, key_id, ikm)


def _decode_tag(value: str) -> bytes:
    if not value.isascii():
        raise AcsError("sig.value_not_ascii")
    try:
        tag = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise AcsError("sig.value_not_base64") from None
    if len(tag) != TAG_BYTES:
        raise AcsError("sig.value_wrong_length")
    if base64.b64encode(tag).decode("ascii") != value:
        raise AcsError("sig.value_non_canonical_base64")
    return tag


def _check(envelope: dict, kind: str, session_id, resolver: KeyResolver) -> Verification:
    signature = envelope[BODY[kind]]["signature"]
    if type(signature) is not dict or any(
            type(signature.get(name)) is not str for name in ("algorithm", "value", "key_id")):
        raise AcsError("sig.malformed_object")
    if signature["algorithm"] != ALGORITHM:
        raise AcsError("sig.unsupported_algorithm")
    received = _decode_tag(signature["value"])
    session_info(session_id)  # refuses a bad session_id before the resolver runs
    key_id = signature["key_id"]
    try:
        ikm = resolver(key_id)
    except KeyError as exc:
        raise AcsError("sig.unknown_key_id") from exc
    except Exception as exc:  # the verifier's key store, not the envelope: -32603
        raise AcsError("internal.key_resolution_failed") from exc
    key = derive_session_key(ikm, session_id)  # bad IKM: internal.ikm_*
    try:
        expected = _tag(key, envelope, kind)
    except AcsError:
        raise AcsError("sig.canonicalisation_failed") from None
    if not hmac.compare_digest(received, expected):
        raise AcsError("sig.tag_mismatch")
    return Verification(Outcome.VERIFIED, key_id=key_id)


def _verify(envelope, kind: str, session_id, resolver: KeyResolver) -> Verification:
    if type(envelope) is not dict or type(envelope.get(BODY[kind])) is not dict:
        return Verification(Outcome.INVALID, "sig.malformed_envelope")
    if "signature" not in envelope[BODY[kind]]:
        return Verification(Outcome.ABSENT)
    try:
        return _check(envelope, kind, session_id, resolver)
    except AcsError as exc:
        return Verification(Outcome.INVALID, exc.reason, cause=exc.__cause__)


def verify_request(envelope: dict, *, resolver: KeyResolver) -> Verification:
    return _verify(envelope, "request", _session_id_of(envelope), resolver)


def verify_response(envelope: dict, *, session_id: str, resolver: KeyResolver) -> Verification:
    if type(envelope) is dict and "error" in envelope:
        if "result" in envelope:  # the schema's oneOf: never both (review 2 fix 2)
            return Verification(Outcome.INVALID, "sig.malformed_envelope")
        return Verification(Outcome.NOT_VERIFIED_ERROR_RESPONSE)
    return _verify(envelope, "response", session_id, resolver)
