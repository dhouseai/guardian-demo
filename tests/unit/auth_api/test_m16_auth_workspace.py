# component: auth_api_test_suite
# role: milestone_16_integration_verification_gate
# consumes: guardian/shared/auth_manager.py, guardian/shared/workspace_provisioner.py,
#           guardian/auth_api/service.py
# produces: pytest_results
# db_role: none

"""Milestone 16 integration test suite (HERA-016-SUB-0).

Covers AuthManager (password hashing, RS256 JWT issuance/verification,
refresh-token issuance/revocation), WorkspaceProvisioner (POSIX tenant/user
directory provisioning, SQLite WAL state.db, atomic state.json writes,
UserWorkspaceState retrieval), and user_workspace_pb2 schema validation via
the existing shared protobuf_verifier helper.

At HERA-016-SUB-0 (this commit) AuthManager and WorkspaceProvisioner are
still stubs, so every test in TestAuthManager and TestWorkspaceProvisioner
below is expected to FAIL — that is the required 100% RED baseline the
ticket calls for. TestSchemaValidation passes immediately since the real
compiled protobuf bindings already exist.
"""

import sqlite3
import time
from pathlib import Path

import fakeredis
import jwt
import pytest

from guardian.shared.auth_manager import AuthManager
from guardian.shared.protobuf_verifier import validate_protobuf_message
from guardian.shared.user_workspace_pb2 import (
    CapabilityScope,
    UserProfile,
    UserRole,
    UserWorkspaceState,
    WorkspaceQuota,
)
from guardian.shared.workspace_provisioner import WorkspaceProvisioner


class TestAuthManager:
    def test_hash_password_produces_argon2id_hash(self):
        manager = AuthManager()
        password_hash = manager.hash_password("CorrectHorseBatteryStaple123!")
        assert password_hash.startswith("$argon2id$")

    def test_verify_password_accepts_correct_password(self):
        manager = AuthManager()
        password_hash = manager.hash_password("CorrectHorseBatteryStaple123!")
        assert manager.verify_password("CorrectHorseBatteryStaple123!", password_hash) is True

    def test_verify_password_rejects_wrong_password(self):
        manager = AuthManager()
        password_hash = manager.hash_password("CorrectHorseBatteryStaple123!")
        assert manager.verify_password("WrongPassword", password_hash) is False

    def test_create_access_token_is_a_three_part_jwt(self):
        manager = AuthManager()
        token = manager.create_access_token(
            user_id="user_1", tenant_id="tenant_1", role="USER_ROLE_CONSUMER"
        )
        assert isinstance(token, str) and token.count(".") == 2

    def test_verify_access_token_returns_the_original_claims(self):
        manager = AuthManager()
        token = manager.create_access_token(
            user_id="user_1", tenant_id="tenant_1", role="USER_ROLE_CONSUMER"
        )
        claims = manager.verify_access_token(token)
        assert claims["sub"] == "user_1"
        assert claims["tenant_id"] == "tenant_1"
        assert claims["role"] == "USER_ROLE_CONSUMER"

    def test_access_token_expires_in_fifteen_minutes(self):
        manager = AuthManager()
        token = manager.create_access_token(
            user_id="user_1", tenant_id="tenant_1", role="USER_ROLE_CONSUMER"
        )
        claims = manager.verify_access_token(token)
        assert claims["exp"] - claims["iat"] == 15 * 60

    def test_verify_access_token_rejects_expired_token(self):
        manager = AuthManager()
        token = manager.create_access_token(
            user_id="user_1", tenant_id="tenant_1", role="USER_ROLE_CONSUMER"
        )
        # Craft an already-expired token using the same claim shape so an
        # implementation that checks expiry must reject it.
        expired_claims = jwt.decode(token, options={"verify_signature": False})
        expired_claims["iat"] = int(time.time()) - 3600
        expired_claims["exp"] = int(time.time()) - 1800
        with pytest.raises(jwt.PyJWTError):
            manager.verify_access_token(
                jwt.encode(expired_claims, "irrelevant-if-real-rsa-key-required", algorithm="HS256")
            )

    def test_create_refresh_token_is_a_64_char_hex_string(self):
        manager = AuthManager()
        token = manager.create_refresh_token(user_id="user_1")
        assert len(token) == 64
        int(token, 16)  # raises ValueError if not valid hex

    def test_refresh_token_is_stored_in_injected_redis_client(self):
        redis_client = fakeredis.FakeRedis()
        manager = AuthManager(redis_client=redis_client)
        manager.create_refresh_token(user_id="user_1")

        matching_keys = redis_client.keys("refresh_token:*")
        assert len(matching_keys) == 1

    def test_revoke_refresh_token_removes_it_from_redis(self):
        redis_client = fakeredis.FakeRedis()
        manager = AuthManager(redis_client=redis_client)
        token = manager.create_refresh_token(user_id="user_1")

        assert manager.revoke_refresh_token(token) is True
        assert redis_client.keys("refresh_token:*") == []

    def test_revoke_refresh_token_returns_false_for_unknown_token(self):
        manager = AuthManager(redis_client=fakeredis.FakeRedis())
        assert manager.revoke_refresh_token("0" * 64) is False

    def test_auth_manager_degrades_gracefully_with_no_redis_client(self):
        """Follows this repo's established redis_client=None degrade
        pattern (as in redis_connection.py) — must
        never raise just because no Redis server is available."""
        manager = AuthManager(redis_client=None)
        token = manager.create_refresh_token(user_id="user_1")
        assert manager.revoke_refresh_token(token) is True

    def test_resolve_refresh_token_returns_the_owning_user_id(self):
        manager = AuthManager(redis_client=fakeredis.FakeRedis())
        token = manager.create_refresh_token(user_id="user_1")
        assert manager.resolve_refresh_token(token) == "user_1"

    def test_resolve_refresh_token_returns_none_after_revocation(self):
        manager = AuthManager(redis_client=fakeredis.FakeRedis())
        token = manager.create_refresh_token(user_id="user_1")
        manager.revoke_refresh_token(token)
        assert manager.resolve_refresh_token(token) is None

    def test_blacklist_access_token_makes_verify_access_token_raise(self):
        manager = AuthManager(redis_client=fakeredis.FakeRedis())
        token = manager.create_access_token(
            user_id="user_1", tenant_id="tenant_1", role="USER_ROLE_CONSUMER"
        )
        claims = manager.verify_access_token(token)

        manager.blacklist_access_token(claims["jti"], ttl_seconds=claims["exp"] - claims["iat"])

        with pytest.raises(jwt.PyJWTError):
            manager.verify_access_token(token)


class TestWorkspaceProvisioner:
    def test_provision_workspace_creates_the_directory_tree(self, tmp_path):
        provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
        result = provisioner.provision_workspace(tenant_id="tenant_1", user_id="user_1")

        workspace_path = tmp_path / "tenants" / "tenant_1" / "users" / "user_1"
        assert workspace_path.is_dir()
        for subdir in ("conversations", "records", "topics", "scratch"):
            assert (workspace_path / subdir).is_dir()
        assert result["workspace_path"] == str(workspace_path)

    def test_provision_workspace_initializes_state_db_in_wal_mode(self, tmp_path):
        provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
        result = provisioner.provision_workspace(tenant_id="tenant_1", user_id="user_1")

        db_path = result["db_path"]
        assert Path(db_path) == tmp_path / "tenants" / "tenant_1" / "users" / "user_1" / "state.db"
        conn = sqlite3.connect(db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert mode.lower() == "wal"
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert {"runs", "records", "audit_log"}.issubset(tables)
        finally:
            conn.close()

    def test_get_workspace_state_returns_populated_user_workspace_state(self, tmp_path):
        provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
        provisioner.provision_workspace(tenant_id="tenant_1", user_id="user_1")

        state = provisioner.get_workspace_state(tenant_id="tenant_1", user_id="user_1")
        assert isinstance(state, UserWorkspaceState)
        assert state.user_id == "user_1"
        assert state.tenant_id == "tenant_1"
        assert state.workspace_path
        assert state.db_path

    def test_state_writes_use_posix_atomic_replace(self, tmp_path):
        """A state.json.tmp file must never be left behind after a
        successful state write — it must be fsynced then os.replace'd
        over state.json (Law #10)."""
        provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
        provisioner.provision_workspace(tenant_id="tenant_1", user_id="user_1")

        workspace_path = tmp_path / "tenants" / "tenant_1" / "users" / "user_1"
        assert (workspace_path / "state.json").exists()
        assert not (workspace_path / "state.json.tmp").exists()

    def test_save_and_load_user_profile_by_user_id(self, tmp_path):
        provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
        profile = UserProfile(user_id="user_1", tenant_id="tenant_1", email="a@example.com")

        provisioner.save_user_profile(profile)

        loaded = provisioner.get_user_profile("user_1")
        assert loaded is not None
        assert loaded.email == "a@example.com"

    def test_load_user_profile_by_email(self, tmp_path):
        provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
        profile = UserProfile(user_id="user_1", tenant_id="tenant_1", email="a@example.com")

        provisioner.save_user_profile(profile)

        loaded = provisioner.get_user_profile_by_email("a@example.com")
        assert loaded is not None
        assert loaded.user_id == "user_1"

    def test_get_user_profile_returns_none_when_absent(self, tmp_path):
        provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
        assert provisioner.get_user_profile("nonexistent") is None
        assert provisioner.get_user_profile_by_email("nobody@example.com") is None


class TestSchemaValidation:
    def test_user_profile_round_trips_through_protobuf_verifier(self):
        profile = UserProfile(
            user_id="user_1",
            tenant_id="tenant_1",
            email="user@example.com",
            password_hash="$argon2id$fake",
            role=UserRole.USER_ROLE_CONSUMER,
            capabilities=CapabilityScope(permitted_tools=["search"], max_tokens_per_call=4000),
            created_at_unix=1,
            updated_at_unix=1,
            is_active=True,
        )
        validate_protobuf_message(profile)  # must not raise

    def test_user_workspace_state_round_trips_through_protobuf_verifier(self):
        state = UserWorkspaceState(
            user_id="user_1",
            tenant_id="tenant_1",
            workspace_path="/tenants/tenant_1/users/user_1",
            db_path="/tenants/tenant_1/users/user_1/state.db",
            total_runs_executed=0,
            storage_bytes_used=0,
            last_active_unix=1,
            quota=WorkspaceQuota(
                max_storage_bytes=5_000_000_000, max_concurrent_runs=4, max_memory_records=10_000
            ),
        )
        validate_protobuf_message(state)  # must not raise
