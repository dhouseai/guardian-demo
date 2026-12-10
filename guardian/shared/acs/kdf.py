# component: shared_acs
# role: acs_hkdf_session_key_derivation
# consumes: input_keying_material, session_id
# produces: hkdf_sha256, session_info, derive_session_key
# db_role: none

"""Per-session HMAC keys (T02 spec §8; decisions T02-5, T02-7; OI-12: the
standard library, no new dependency).

HKDF (RFC 5869) with SHA-256, 32-byte output, empty salt (RFC 5869 §2.2:
HashLen zero bytes, which gives the same PRK). info = the 39 ASCII bytes
"HERA ACS v0.1.0 HMAC-SHA256 session key", one 0x00, then the 16-byte RFC
9562 network-order session_id (UUID.bytes, not bytes_le): 56 bytes. The IKM
must be exact `bytes` of at least 32 bytes; its CSPRNG origin is a
provisioning requirement (T12, AD-3) that can't be checked here. One key per
session, both directions. The IKM comes from the signer's configuration or
the verifier's resolver, never from the peer, so a bad one is internal.*
(-32603), never sig.* (review 2 fix 3)."""

import hashlib
import hmac

from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.identifiers import session_uuid_bytes

LABEL = b"HERA ACS v0.1.0 HMAC-SHA256 session key"
MIN_IKM_BYTES = 32
KEY_BYTES = 32
_HASH_LEN = 32


def hkdf_sha256(ikm: bytes, *, salt: bytes, info: bytes, length: int) -> bytes:
    """RFC 5869 extract-then-expand with HMAC-SHA256."""
    if not 0 < length <= 255 * _HASH_LEN:
        raise ValueError("length out of range")
    prk = hmac.new(salt or bytes(_HASH_LEN), ikm, hashlib.sha256).digest()
    okm, block, counter = b"", b"", 1
    while len(okm) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        okm += block
        counter += 1
    return okm[:length]


def session_info(session_id: str) -> bytes:
    """The 56-byte HKDF info for a session (refuses an invalid session_id)."""
    return LABEL + b"\x00" + session_uuid_bytes(session_id)


def derive_session_key(ikm: bytes, session_id: str) -> bytes:
    """The 32-byte HMAC-SHA256 key for one ACS session."""
    info = session_info(session_id)  # validated before the IKM is touched
    if type(ikm) is not bytes:
        raise AcsError("internal.ikm_type")
    if len(ikm) < MIN_IKM_BYTES:
        raise AcsError("internal.ikm_too_short")
    return hkdf_sha256(ikm, salt=b"", info=info, length=KEY_BYTES)
