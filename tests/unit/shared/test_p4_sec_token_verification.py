# component: p4_security_test_suite
# role: access_token_forgery_verification_gate
# consumes: guardian/shared/auth_manager.py
# produces: pytest_results
# db_role: none

"""Phase 4 security workstream (P4-SEC-2), HERA-SEC-AUTHN-001..004.

Every verifier (query_api here, and HERA's other services) accepts a caller
only through AuthManager.verify_access_token, so a forged token refused
here is refused everywhere. The existing tests cover a malformed string, an
expired token and a revoked jti; these cover forgery: an unsigned token
(alg "none"), an HMAC token keyed with the verifier's public key (algorithm
confusion), a token signed by another RSA key, and a genuine token whose
claims were edited after signing. All identities are synthetic."""

import base64
import hashlib
import hmac
import json
import time

import fakeredis
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from guardian.shared.auth_manager import AuthManager

USER, TENANT, VICTIM_TENANT = "sec-user", "sec-tenant", "sec-victim-tenant"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _segment(value: dict) -> str:
    return _b64(json.dumps(value, separators=(",", ":")).encode())


def claims(tenant_id: str = TENANT) -> dict:
    now = int(time.time())
    return {
        "sub": USER,
        "tenant_id": tenant_id,
        "role": "USER_ROLE_CONSUMER",
        "iat": now,
        "exp": now + 600,
        "jti": "sec-jti",
    }


def unsigned_token(auth: AuthManager) -> str:
    return f"{_segment({'alg': 'none', 'typ': 'JWT'})}.{_segment(claims())}."


def hmac_with_public_key(auth: AuthManager) -> str:
    """HS256 keyed with the verifier's own public PEM: the classic
    algorithm-confusion forgery (PyJWT refuses to build it, so by hand)."""
    signing_input = f"{_segment({'alg': 'HS256', 'typ': 'JWT'})}.{_segment(claims())}"
    digest = hmac.new(auth._public_key_pem, signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(digest)}"


def foreign_key_token(auth: AuthManager) -> str:
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = other.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return jwt.encode(claims(), pem, algorithm="RS256")


def tampered_tenant_token(auth: AuthManager) -> str:
    """A genuine token whose tenant_id was edited after signing."""
    header, _, signature = auth.create_access_token(USER, TENANT, "USER_ROLE_CONSUMER").split(".")
    return f"{header}.{_segment(claims(VICTIM_TENANT))}.{signature}"


FORGERIES = {
    "alg_none": unsigned_token,
    "hs256_keyed_with_public_key": hmac_with_public_key,
    "signed_by_another_key": foreign_key_token,
    "claims_edited_after_signing": tampered_tenant_token,
}


@pytest.fixture(autouse=True)
def no_configured_keys(monkeypatch):
    for name in ("PRIVATE", "PUBLIC"):
        monkeypatch.delenv(f"GUARDIAN_JWT_{name}_KEY_PEM", raising=False)
        monkeypatch.delenv(f"GUARDIAN_JWT_{name}_KEY_PEM_FILE", raising=False)


@pytest.fixture
def auth():
    return AuthManager(redis_client=fakeredis.FakeRedis())


@pytest.mark.parametrize("forge", FORGERIES.values(), ids=FORGERIES.keys())
def test_a_forged_token_is_refused(auth, forge):
    with pytest.raises(jwt.PyJWTError):
        auth.verify_access_token(forge(auth))


@pytest.mark.parametrize("forge", FORGERIES.values(), ids=FORGERIES.keys())
def test_a_verify_only_service_refuses_the_same_forgeries(auth, forge, monkeypatch):
    """query_api (and HERA's other services) run verify-only in deployment
    (GUARDIAN_JWT_PUBLIC_KEY_PEM only, HERA-022); the refusal doesn't depend
    on the mode."""
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM", auth._public_key_pem.decode())
    verifier = AuthManager(redis_client=fakeredis.FakeRedis())
    assert verifier._private_key_pem is None  # really verify-only
    with pytest.raises(jwt.PyJWTError):
        verifier.verify_access_token(forge(auth))


def test_the_genuine_token_the_forgeries_start_from_verifies(auth):
    """Control: the same claims, signed properly, are accepted, so the
    refusals above are about the signature and not the claims."""
    token = auth.create_access_token(USER, TENANT, "USER_ROLE_CONSUMER")
    assert auth.verify_access_token(token)["tenant_id"] == TENANT
