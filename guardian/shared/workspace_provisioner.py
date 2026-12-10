# component: shared_mimo_hub
# role: posix_multi_tenant_workspace_provisioner
# consumes: guardian/shared/user_workspace_pb2.py, guardian/shared/tenant_registration.py, sqlite3
# produces: WorkspaceProvisioner (re-exports TenantAlreadyExists, EmailAlreadyRegistered)
# db_role: posix_atomic_file_backed

"""Multi-tenant POSIX workspace provisioning and SQLite WAL state engine
(HERA-016-SUB-2).

Mirrors two existing repo conventions rather than inventing new ones:
SQLiteWALBroker's WAL PRAGMA + table-init pattern (event_broker.py) for
each user's own state.db, and query_api_state.py's tmp-file + fsync +
os.replace idiom for state.json. base_dir defaults to
`memory/long_term/tenants/` resolved from the repo root the same way
event_broker.py resolves its own default path, and is overridable (the
same injectable-path shape SQLiteWALBroker's db_path parameter already
has) so tests never touch the real repo's memory/long_term/ tree.
"""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

from guardian.shared import tenant_registration
from guardian.shared.tenant_registration import (  # noqa: F401  (re-exported)
    EmailAlreadyRegistered,
    TenantAlreadyExists,
)
from guardian.shared.user_workspace_pb2 import UserProfile, UserWorkspaceState, WorkspaceQuota

_WORKSPACE_SUBDIRS = ("conversations", "records", "topics", "scratch")


class WorkspaceProvisioner:
    def __init__(self, base_dir: Optional[str] = None):
        if base_dir is not None:
            self._base_dir = Path(base_dir)
        else:
            repo_root = Path(__file__).resolve().parents[2]
            self._base_dir = repo_root / "memory" / "long_term"

    def _workspace_path(self, tenant_id: str, user_id: str) -> Path:
        return self._base_dir / "tenants" / tenant_id / "users" / user_id

    def provision_workspace(self, tenant_id: str, user_id: str) -> Dict[str, Any]:
        workspace_path = self._workspace_path(tenant_id, user_id)
        for subdir in _WORKSPACE_SUBDIRS:
            (workspace_path / subdir).mkdir(parents=True, exist_ok=True)

        db_path = workspace_path / "state.db"
        self._init_state_db(db_path)

        if not (workspace_path / "state.json").exists():
            self._write_state_json(
                workspace_path,
                {
                    "user_id": user_id,
                    "tenant_id": tenant_id,
                    "total_runs_executed": 0,
                    "storage_bytes_used": 0,
                },
            )

        return {
            "workspace_path": str(workspace_path),
            "db_path": str(db_path),
            "status": "provisioned",
        }

    def get_workspace_state(self, tenant_id: str, user_id: str) -> UserWorkspaceState:
        workspace_path = self._workspace_path(tenant_id, user_id)
        db_path = workspace_path / "state.db"

        state_json_path = workspace_path / "state.json"
        stored_state: Dict[str, Any] = {}
        if state_json_path.exists():
            with open(state_json_path, "r") as f:
                stored_state = json.load(f)

        last_active_unix = 0
        if db_path.exists():
            conn = sqlite3.connect(str(db_path))
            try:
                row = conn.execute("SELECT MAX(created_at_unix) FROM runs").fetchone()
                last_active_unix = row[0] or 0
            finally:
                conn.close()

        return UserWorkspaceState(
            user_id=user_id,
            tenant_id=tenant_id,
            workspace_path=str(workspace_path),
            db_path=str(db_path),
            total_runs_executed=stored_state.get("total_runs_executed", 0),
            storage_bytes_used=stored_state.get("storage_bytes_used", 0),
            last_active_unix=last_active_unix,
            quota=WorkspaceQuota(),
        )

    def find_tenant_case_variant(self, tenant_id: str) -> Optional[str]:
        """An existing tenant directory whose name differs from tenant_id
        only by case ("Acme" for "acme"), else None. On a case-insensitive
        filesystem (Windows, macOS, or a bind mount from one) the two would
        share one directory, including the tenant's ATDP sessions
        (HERA-023-SUB-0), so /auth/register refuses the second spelling."""
        tenants_dir = self._base_dir / "tenants"
        if not tenants_dir.is_dir():
            return None
        wanted = tenant_id.lower()
        for entry in tenants_dir.iterdir():
            if entry.is_dir() and entry.name != tenant_id and entry.name.lower() == wanted:
                return entry.name
        return None

    def tenant_directory_exists(self, tenant_id: str) -> bool:
        """Whether tenants/{tenant_id} exists in this or another spelling."""
        if (self._base_dir / "tenants" / tenant_id).exists():
            return True
        return self.find_tenant_case_variant(tenant_id) is not None

    def register_user(self, profile: UserProfile) -> None:
        """Creates profile's tenant with profile as its first user, plus
        the workspace (P4-SEC F01); see tenant_registration.register_user.
        Never joins an existing tenant: no authorised admission path for
        that exists yet."""
        tenant_registration.register_user(self, profile)

    def save_user_profile(self, profile: UserProfile) -> None:
        """Upserts one UserProfile (by user_id) into the cross-tenant
        registry.db — the lookup-by-email path /auth/token needs exists
        before any tenant_id/user_id is known, so it can't live inside a
        single user's own per-workspace state.db."""
        conn = self._registry_connection()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO users (user_id, email, profile_bytes) VALUES (?, ?, ?)",
                (profile.user_id, profile.email, profile.SerializeToString()),
            )
            conn.execute(  # keeps every profile's tenant registered (P4-SEC F01)
                "INSERT OR IGNORE INTO tenants VALUES (?, ?)",
                (tenant_registration.tenant_key(profile.tenant_id), profile.tenant_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        return self._load_user_profile("user_id", user_id)

    def get_user_profile_by_email(self, email: str) -> Optional[UserProfile]:
        return self._load_user_profile("email", email)

    def _load_user_profile(self, column: str, value: str) -> Optional[UserProfile]:
        conn = self._registry_connection()
        try:
            row = conn.execute(
                f"SELECT profile_bytes FROM users WHERE {column} = ?", (value,)
            ).fetchone()
        finally:
            conn.close()
        return UserProfile.FromString(row[0]) if row else None

    def _registry_connection(self) -> sqlite3.Connection:
        registry_dir = self._base_dir / "tenants"
        registry_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(registry_dir / "registry.db"))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                profile_bytes BLOB NOT NULL
            )
            """
        )
        tenant_registration.ensure_tenant_registry(conn)
        return conn

    @staticmethod
    def _init_state_db(db_path: Path) -> None:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at_unix INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY,
                    content TEXT,
                    created_at_unix INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    detail TEXT,
                    created_at_unix INTEGER NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _write_state_json(workspace_path: Path, state: Dict[str, Any]) -> None:
        state_path = workspace_path / "state.json"
        tmp_path = state_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(state, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(state_path))
