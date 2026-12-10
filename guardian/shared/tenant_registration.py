# component: shared_mimo_hub
# role: atomic_tenant_and_user_registration
# consumes: guardian/shared/workspace_provisioner.py (registry.db),
#           guardian/shared/user_workspace_pb2.py
# produces: TenantAlreadyExists, EmailAlreadyRegistered, tenant_key, RESERVED_TENANT_KEYS,
#           ensure_tenant_registry, register_user
# db_role: posix_atomic_file_backed

"""Registering a user creates their tenant (P4-SEC F01, review round one).

registry.db's tenants table holds one row per tenant, keyed by tenant_key
(the tenant ID lowercased: IDs are ASCII [A-Za-z0-9_-], so "Acme" and
"acme" share a key, as they share a directory on a case-insensitive
filesystem). register_user claims the tenant and inserts the user in one
SQLite transaction, taken with BEGIN IMMEDIATE so registrations are
serialised: of two concurrent registrations for any spellings of one
tenant, only one commits. Inside it, a tenant directory that already exists
(in any spelling) refuses the claim too: tenant data with no registered
member, such as migrated or anonymous sessions, is an existing tenant.

The workspace is created after the commit. If that fails, the user's
workspace is removed, then the empty users/ and tenant directories, and only
once the workspace is gone are the rows deleted, so a failed registration
doesn't keep the tenant ID. If the workspace can't be removed, the rows
stay: the account is consistent, and /auth/token re-runs the idempotent
provision_workspace, as it does after a crash between the commit and the
workspace. A directory another writer filled meanwhile is kept, and then
blocks the tenant as data.

Registries from before this table are migrated once (PRAGMA user_version 1):
every registered profile's tenant gets its row.

Split from workspace_provisioner (which re-exports the exceptions and calls
these functions) to keep that module under the 300-line limit."""

import logging
import shutil
import sqlite3

from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID
from guardian.shared.user_workspace_pb2 import UserProfile

logger = logging.getLogger(__name__)

REGISTRY_VERSION = 1


class TenantAlreadyExists(Exception):
    """The tenant is already provisioned, so a registration can't create it."""


class EmailAlreadyRegistered(Exception):
    """Another user already has this email."""


def tenant_key(tenant_id: str) -> str:
    return tenant_id.lower()


# P4-SEC F10b review #3: the server's anonymous identity
# (atdp_paths.ANONYMOUS_TENANT_ID) stamps every unauthenticated turn's data,
# so no registration may take it, in any spelling. A tenant registered under
# it before this rule is left as it is, never merged with anonymous data.
RESERVED_TENANT_KEYS = frozenset({tenant_key(ANONYMOUS_TENANT_ID)})


def ensure_tenant_registry(conn: sqlite3.Connection) -> None:
    """Creates the tenants table, and migrates a registry from before it."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS tenants (tenant_key TEXT PRIMARY KEY, tenant_id TEXT NOT NULL)"
    )
    if conn.execute("PRAGMA user_version").fetchone()[0] >= REGISTRY_VERSION:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if conn.execute("PRAGMA user_version").fetchone()[0] < REGISTRY_VERSION:
            for (profile_bytes,) in conn.execute("SELECT profile_bytes FROM users").fetchall():
                tenant_id = UserProfile.FromString(profile_bytes).tenant_id
                conn.execute(
                    "INSERT OR IGNORE INTO tenants VALUES (?, ?)",
                    (tenant_key(tenant_id), tenant_id),
                )
            conn.execute(f"PRAGMA user_version = {REGISTRY_VERSION}")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def register_user(provisioner, profile: UserProfile) -> None:
    """Claims profile.tenant_id, saves the profile and provisions its
    workspace, or changes nothing it can undo. TenantAlreadyExists if the
    tenant has a row or a directory in any spelling, or is reserved;
    EmailAlreadyRegistered for a taken email. A workspace failure is
    re-raised after the undo."""
    if tenant_key(profile.tenant_id) in RESERVED_TENANT_KEYS:
        raise TenantAlreadyExists(profile.tenant_id)  # before anything is written
    conn = provisioner._registry_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if provisioner.tenant_directory_exists(profile.tenant_id):
                raise TenantAlreadyExists(profile.tenant_id)
            _insert(
                conn,
                "INSERT INTO tenants VALUES (?, ?)",
                (tenant_key(profile.tenant_id), profile.tenant_id),
                TenantAlreadyExists(profile.tenant_id),
            )
            _insert(
                conn,
                "INSERT INTO users (user_id, email, profile_bytes) VALUES (?, ?, ?)",
                (profile.user_id, profile.email, profile.SerializeToString()),
                EmailAlreadyRegistered(profile.email),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    finally:
        conn.close()
    try:
        provisioner.provision_workspace(tenant_id=profile.tenant_id, user_id=profile.user_id)
    except BaseException:
        _undo_registration(provisioner, profile)
        raise


def _insert(conn: sqlite3.Connection, sql: str, values: tuple, refusal: Exception) -> None:
    try:
        conn.execute(sql, values)
    except sqlite3.IntegrityError as exc:
        raise refusal from exc


def _undo_registration(provisioner, profile: UserProfile) -> None:
    """Best effort, after a workspace failure; never raises."""
    workspace = provisioner._workspace_path(profile.tenant_id, profile.user_id)
    shutil.rmtree(workspace, ignore_errors=True)
    if workspace.exists():
        logger.error("kept registration of %s: its workspace can't be removed", profile.user_id)
        return
    for directory in (workspace.parent, workspace.parent.parent):  # users/, then the tenant
        try:
            directory.rmdir()
        except OSError:  # not empty (another writer's data), or already gone
            break
    try:
        conn = provisioner._registry_connection()
        try:
            with conn:
                conn.execute("DELETE FROM users WHERE user_id = ?", (profile.user_id,))
                conn.execute(
                    "DELETE FROM tenants WHERE tenant_key = ?", (tenant_key(profile.tenant_id),)
                )
        finally:
            conn.close()
    except sqlite3.Error:
        logger.exception("kept registration of %s: its rows can't be deleted", profile.user_id)
