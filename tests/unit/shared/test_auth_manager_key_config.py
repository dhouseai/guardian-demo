# component: m22_test_suite
# role: auth_manager_key_distribution_verification_gate
# consumes: guardian/shared/auth_manager.py
# produces: pytest_results
# db_role: none

"""HERA-022 deployment: JWT keys from *_FILE paths (Docker secrets), issuer
mode (private key only, public derived) and verify-only mode (public key
only) — so a token minted by auth_api verifies in query_api and graph."""

import threading
import time

import fakeredis
import jwt
import pytest
import redis
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from guardian.shared import auth_manager as auth_manager_module
from guardian.shared.auth_manager import AuthManager

ENV_VARS = (
    "GUARDIAN_JWT_PRIVATE_KEY_PEM",
    "GUARDIAN_JWT_PUBLIC_KEY_PEM",
    "GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE",
    "GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE",
    "GUARDIAN_JWT_KEY_ROLE",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def key_files(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_path = tmp_path / "jwt_private.pem"
    public_path = tmp_path / "jwt_public.pem"
    private_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    public_path.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    return private_path, public_path


def _issuer(monkeypatch, private_path):
    monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE", str(private_path))
    manager = AuthManager()
    monkeypatch.delenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE")
    return manager


def _verifier(monkeypatch, public_path):
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", str(public_path))
    manager = AuthManager()
    monkeypatch.delenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE")
    return manager


def test_token_from_issuer_verifies_in_a_separate_verifier(monkeypatch, key_files):
    private_path, public_path = key_files
    issuer = _issuer(monkeypatch, private_path)
    verifier = _verifier(monkeypatch, public_path)

    token = issuer.create_access_token(user_id="u1", tenant_id="t1", role="consumer")

    assert verifier.verify_access_token(token)["tenant_id"] == "t1"


def test_issuer_derives_its_public_key(monkeypatch, key_files):
    issuer = _issuer(monkeypatch, key_files[0])

    token = issuer.create_access_token(user_id="u1", tenant_id="t1", role="consumer")

    assert issuer.verify_access_token(token)["sub"] == "u1"


def test_verifier_cannot_mint_tokens(monkeypatch, key_files):
    verifier = _verifier(monkeypatch, key_files[1])

    with pytest.raises(RuntimeError):
        verifier.create_access_token(user_id="u1", tenant_id="t1", role="consumer")


def test_unconfigured_services_do_not_trust_each_other():
    token = AuthManager().create_access_token(user_id="u1", tenant_id="t1", role="consumer")

    with pytest.raises(jwt.InvalidSignatureError):
        AuthManager().verify_access_token(token)


def test_empty_values_from_compose_count_as_unset(monkeypatch):
    monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE", "")
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", "")
    manager = AuthManager()

    token = manager.create_access_token(user_id="u1", tenant_id="t1", role="consumer")
    assert manager.verify_access_token(token)["sub"] == "u1"


def test_missing_key_file_is_an_error_not_a_random_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", str(tmp_path / "missing.pem"))

    with pytest.raises(FileNotFoundError):
        AuthManager()


class TestRequiredRedis:
    def test_without_a_factory_the_in_process_fallback_is_kept(self):
        manager = AuthManager()
        manager.blacklist_access_token("j1", ttl_seconds=60)

        assert manager._is_access_token_revoked("j1") is True

    def test_required_redis_down_fails_fast_between_retries(self, monkeypatch):
        now = [100.0]
        monkeypatch.setattr(auth_manager_module.time, "monotonic", lambda: now[0])
        attempts = []
        manager = AuthManager(redis_factory=lambda: attempts.append(1))

        for _ in range(3):
            with pytest.raises(redis.exceptions.ConnectionError):
                manager._is_access_token_revoked("j1")
            manager._reconnect_thread.join(timeout=5)
        assert attempts == [1]

        now[0] += auth_manager_module.REDIS_RETRY_INTERVAL_SECONDS
        with pytest.raises(redis.exceptions.ConnectionError):
            manager._is_access_token_revoked("j1")
        manager._reconnect_thread.join(timeout=5)
        assert attempts == [1, 1]

    def test_reconnect_never_blocks_the_caller(self):
        release = threading.Event()
        server = fakeredis.FakeRedis()
        manager = AuthManager(redis_factory=lambda: release.wait(5) and server)

        started = time.monotonic()
        with pytest.raises(redis.exceptions.ConnectionError):
            manager._is_access_token_revoked("j1")
        assert time.monotonic() - started < 1.0  # the slow connect runs elsewhere

        release.set()
        manager._reconnect_thread.join(timeout=5)
        assert manager.redis_client is server

    def test_required_redis_reconnects_and_sees_revocations(self):
        server = fakeredis.FakeRedis()
        server.set("revoked_tokens:j1", "1")
        manager = AuthManager(redis_factory=lambda: server)

        with pytest.raises(redis.exceptions.ConnectionError):
            manager._is_access_token_revoked("j1")
        manager._reconnect_thread.join(timeout=5)

        assert manager._is_access_token_revoked("j1") is True
        assert manager.redis_client is server


class TestRequiredRedisAtTheGateways:
    """auth_api and query_api answer a required-but-down Redis with a
    retryable 503, like the graph service, not a 500."""

    def _down_manager(self):
        manager = AuthManager(redis_factory=lambda: None)
        token = manager.create_access_token(user_id="u1", tenant_id="t1", role="consumer")
        return manager, {"Authorization": f"Bearer {token}"}

    def test_auth_api(self, monkeypatch):
        from fastapi.testclient import TestClient

        from guardian.auth_api import service as auth_service

        manager, headers = self._down_manager()
        monkeypatch.setattr(auth_service, "auth_manager", manager)

        response = TestClient(auth_service.app).get("/workspaces/me", headers=headers)

        assert response.status_code == 503
        assert response.headers["Retry-After"] == "5"

    def test_query_api(self, monkeypatch):
        from fastapi.testclient import TestClient

        from guardian.query_api import service as query_service

        manager, headers = self._down_manager()
        monkeypatch.setattr(query_service, "auth_manager", manager)

        response = TestClient(query_service.app).post(
            "/query/stream", json={"query": "q", "session_id": "s1"}, headers=headers
        )

        assert response.status_code == 503
        assert response.headers["Retry-After"] == "5"
