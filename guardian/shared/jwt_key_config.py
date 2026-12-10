# component: shared_mimo_hub
# role: jwt_key_configuration
# consumes: GUARDIAN_JWT_*_KEY_PEM / GUARDIAN_JWT_*_KEY_PEM_FILE, cryptography
# produces: resolve_rsa_keypair, KeyConfigError
# db_role: none

"""Where AuthManager's RS256 keys come from (HERA-019, HERA-022), split out
of auth_manager.py (P4-SEC F17 review), which re-exports both names.
Configured keys fail closed at construction; see resolve_rsa_keypair.

The deployment boundary is explicit (P4-SEC F17 finalisation): compose sets
GUARDIAN_JWT_KEY_ROLE on every service that issues or verifies tokens. With a
role set, the role's key must be configured and usable, and no key is ever
generated. Only without it (tests and standalone runs, which construct
AuthManager() with nothing configured) does the per-instance dev keypair
remain, because empty variables alone can't tell a test from a deployment
whose .env is missing."""

import errno
import os
from typing import Any, Optional

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

KEY_ROLE_VARIABLE = "GUARDIAN_JWT_KEY_ROLE"
KEY_ROLES = ("issuer", "verifier")


class KeyConfigError(ValueError):
    """A JWT key configuration that can't be used: an empty file, a PEM that
    isn't an RSA key of the expected kind, a public key that doesn't match
    the configured private key, both an inline key and a file for the same
    key, or a GUARDIAN_JWT_KEY_ROLE whose key is missing or wrongly present
    (P4-SEC F17 review)."""


def _role() -> Optional[str]:
    role = os.environ.get(KEY_ROLE_VARIABLE)
    if role is not None and role not in KEY_ROLES:
        raise KeyConfigError(f"{KEY_ROLE_VARIABLE} must be one of {KEY_ROLES}, not {role!r}")
    return role


def _configured_key(name: str) -> Optional[bytes]:
    """A key from GUARDIAN_JWT_{name}_KEY_PEM (inline PEM) or, failing that,
    GUARDIAN_JWT_{name}_KEY_PEM_FILE (a path — the Docker-secrets convention,
    e.g. /run/secrets/...). An empty value counts as unset, since compose
    substitutes "" for a variable missing from .env. A configured file
    that can't be read, or is empty (e.g. a placeholder created by a bind
    mount), is an error, not a silent fallback to a random key."""
    inline = os.environ.get(f"GUARDIAN_JWT_{name}_KEY_PEM")
    path = os.environ.get(f"GUARDIAN_JWT_{name}_KEY_PEM_FILE")
    if inline and path:
        raise KeyConfigError(
            f"set GUARDIAN_JWT_{name}_KEY_PEM or GUARDIAN_JWT_{name}_KEY_PEM_FILE, not both"
        )
    if inline:
        return inline.encode()
    if path:
        try:
            with open(path, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            message = f"GUARDIAN_JWT_{name}_KEY_PEM_FILE names a missing file (see .env.example)"
            raise FileNotFoundError(errno.ENOENT, message, path) from None
        if not data.strip():
            raise KeyConfigError(f"GUARDIAN_JWT_{name}_KEY_PEM_FILE {path!r} is empty")
        return data
    return None


def _load_configured(name: str, pem: bytes, loader, kind) -> Any:
    try:
        key = loader(pem)
    except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
        raise KeyConfigError(f"GUARDIAN_JWT_{name}_KEY: not a readable PEM key ({exc})") from None
    if not isinstance(key, kind):
        raise KeyConfigError(f"GUARDIAN_JWT_{name}_KEY: not an RSA key (RS256 needs one)")
    return key


def resolve_rsa_keypair(
    private_key_pem: Optional[bytes], public_key_pem: Optional[bytes]
) -> tuple[Optional[bytes], bytes]:
    """(private, public). HERA-022 deployment modes, besides explicit
    arguments: issuer (private key configured; public derived from it),
    verifier (public key only — private is None and create_access_token
    refuses), or neither configured (per-instance random dev keypair, only
    with no GUARDIAN_JWT_KEY_ROLE). Configured keys are checked here, at
    construction: one that isn't an RSA PEM, or a public key that doesn't
    match the private key, raises KeyConfigError instead of failing on each
    request later. A role requires its key: issuer the private key,
    verifier the public key and never the private one."""
    if private_key_pem and public_key_pem:
        return private_key_pem, public_key_pem

    role = _role()
    configured_private = _configured_key("PRIVATE")
    configured_public = _configured_key("PUBLIC")
    if role == "issuer" and not configured_private:
        raise KeyConfigError(
            f"{KEY_ROLE_VARIABLE}=issuer needs GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE; "
            "no key is generated for a deployed service (see .env.example)"
        )
    if role == "verifier" and (configured_private or not configured_public):
        raise KeyConfigError(
            f"{KEY_ROLE_VARIABLE}=verifier needs GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE "
            "and no private key; "
            "no key is generated for a deployed service (see .env.example)"
        )
    public_key = None
    if configured_public:
        public_key = _load_configured(
            "PUBLIC", configured_public, serialization.load_pem_public_key, rsa.RSAPublicKey
        )
    if configured_private:
        private_key = _load_configured(
            "PRIVATE",
            configured_private,
            lambda pem: serialization.load_pem_private_key(pem, password=None),
            rsa.RSAPrivateKey,
        )
        derived = private_key.public_key()
        if public_key is not None:
            if public_key.public_numbers() != derived.public_numbers():
                raise KeyConfigError(
                    "GUARDIAN_JWT_PUBLIC_KEY doesn't match GUARDIAN_JWT_PRIVATE_KEY")
            return configured_private, configured_public
        return configured_private, derived.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    if configured_public:
        return None, configured_public

    # Reached only with no role and nothing configured (checked above).
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem
