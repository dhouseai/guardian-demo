# component: p4_security_test_suite
# role: access_token_required_claims_gate
# consumes: guardian/shared/auth_manager.py, guardian/query_api/service.py
# produces: pytest_results
# db_role: none

"""P4-SEC F09 (Low): a token signed with HERA's real key but without exp was
accepted (GAP-04), so it never expired. AuthManager.verify_access_token now
requires exp, iat, sub, tenant_id and jti (review: revocation is by jti, so
a token without one could never be revoked); a token missing any of them is
a jwt.MissingRequiredClaimError, a PyJWTError, so every route's existing 401
mapping applies. Synthetic keys and identities only."""

import time

import fakeredis
import jwt
import pytest
from fastapi.testclient import TestClient

from guardian.query_api import service
from guardian.shared.auth_manager import REQUIRED_CLAIMS, AuthManager


@pytest.fixture
def manager():
    return AuthManager(redis_client=fakeredis.FakeRedis())


def signed(manager, **claims):
    """A token signed with manager's own (real) private key."""
    return jwt.encode(claims, manager._private_key_pem, algorithm="RS256")


def complete():
    now = int(time.time())
    return {
        "sub": "user-f09",
        "tenant_id": "tenant-f09",
        "iat": now,
        "exp": now + 600,
        "jti": "jti-f09",
    }


def test_the_required_claims_are_the_decided_four_and_jti():
    assert set(REQUIRED_CLAIMS) == {"exp", "iat", "sub", "tenant_id", "jti"}


@pytest.mark.parametrize("missing", REQUIRED_CLAIMS)
def test_a_real_key_token_missing_a_required_claim_is_refused(manager, missing):
    claims = {k: v for k, v in complete().items() if k != missing}
    with pytest.raises(jwt.MissingRequiredClaimError, match=missing):
        manager.verify_access_token(signed(manager, **claims))


def test_a_complete_real_key_token_is_accepted(manager):
    assert manager.verify_access_token(signed(manager, **complete()))["sub"] == "user-f09"


def test_tokens_heras_issuer_mints_still_verify(manager):
    token = manager.create_access_token("user-f09", "tenant-f09", "USER_ROLE_CONSUMER")
    claims = manager.verify_access_token(token)
    assert set(REQUIRED_CLAIMS) <= set(claims)


def test_an_expired_token_is_still_refused(manager):
    claims = {**complete(), "exp": int(time.time()) - 60}
    with pytest.raises(jwt.ExpiredSignatureError):
        manager.verify_access_token(signed(manager, **claims))


def test_a_token_without_exp_is_a_401_on_query_stream(manager, monkeypatch):
    """GAP-04 through a route: the never-expiring token no longer works."""
    monkeypatch.setattr(service, "auth_manager", manager)
    claims = {k: v for k, v in complete().items() if k != "exp"}
    response = TestClient(service.app).post(
        "/query/stream",
        json={"query": "relativity", "session_id": "s-f09"},
        headers={"Authorization": f"Bearer {signed(manager, **claims)}", "x-client-id": "f09"},
    )
    assert response.status_code == 401
