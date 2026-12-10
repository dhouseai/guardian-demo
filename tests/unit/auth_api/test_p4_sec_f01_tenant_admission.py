# component: p4_security_test_suite
# role: tenant_admission_verification_gate
# consumes: guardian/auth_api/service.py, guardian/shared/workspace_provisioner.py,
#           guardian/shared/tenant_registration.py
# produces: pytest_results
# db_role: none

"""P4-SEC F01 (High): /auth/register let anyone join an existing tenant by
naming it. Now a registration only creates a new tenant; an existing one,
whether it has members or only data on disk, is refused (409) before any
profile, workspace or token exists, and knowing a tenant's ID authorises
nothing. The repository has no authorised path for adding a user to an
existing tenant, so that path fails closed. The tenant, user and role come
from the server, never from extra body fields.

Review round one: the claim is a tenants row keyed by the lowercased ID,
inserted with the user in one SQLite transaction, so case variants racing
have one winner; a failed workspace is cleaned up and the rows undone, so it
doesn't keep the tenant ID. Synthetic identities only."""

import sqlite3
import threading

import jwt
import pytest
from fastapi.testclient import TestClient

from guardian.auth_api import service
from guardian.shared import tenant_registration
from guardian.shared.user_workspace_pb2 import UserProfile
from guardian.shared.workspace_provisioner import (
    EmailAlreadyRegistered,
    TenantAlreadyExists,
    WorkspaceProvisioner,
)

PASSWORD = "correct horse battery"
TENANT = "p4-sec-acme"


def _register(client, email, tenant_id=TENANT, **extra):
    body = {"email": email, "password": PASSWORD, "tenant_id": tenant_id, **extra}
    return client.post("/auth/register", json=body)


def _login(client, email):
    return client.post("/auth/token", json={"email": email, "password": PASSWORD})


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if "registry.db" not in p.name)


def test_first_registration_provisions_a_new_tenant(client, tmp_path):
    response = _register(client, "founder@example.com")

    assert response.status_code == 201
    user_id = response.json()["user_id"]
    assert (tmp_path / "tenants" / TENANT / "users" / user_id / "state.db").exists()
    token = _login(client, "founder@example.com").json()["access_token"]
    claims = jwt.decode(token, options={"verify_signature": False})
    assert (claims["sub"], claims["tenant_id"]) == (user_id, TENANT)


def test_supplying_an_existing_tenant_id_does_not_join_it(client, tmp_path):
    assert _register(client, "victim@example.com").status_code == 201
    before = _tree(tmp_path)

    response = _register(client, "outsider@example.com")

    assert response.status_code == 409
    assert _login(client, "outsider@example.com").status_code == 401
    assert service.provisioner.get_user_profile_by_email("outsider@example.com") is None
    assert _tree(tmp_path) == before


def test_a_tenant_with_only_data_on_disk_cannot_be_claimed(client, tmp_path):
    """Tenant data without members (migrated or unbound sessions) is an
    existing tenant: the first registrant must not inherit it."""
    session = tmp_path / "tenants" / TENANT / "atdp_trajectories" / "s1.json"
    session.parent.mkdir(parents=True)
    session.write_text('{"tenant_id": "p4-sec-acme", "steps": []}', encoding="utf-8")
    before = _tree(tmp_path)

    assert _register(client, "guesser@example.com").status_code == 409
    assert _tree(tmp_path) == before
    assert service.provisioner.get_user_profile_by_email("guesser@example.com") is None


def test_a_tenant_with_members_but_no_directory_is_still_refused(client, tmp_path):
    assert _register(client, "victim@example.com", tenant_id="Acme").status_code == 201
    (tmp_path / "tenants" / "Acme").rename(tmp_path / "moved-away")

    for spelling in ("Acme", "acme"):
        assert _register(client, f"{spelling}@example.com", tenant_id=spelling).status_code == 409
    assert not (tmp_path / "tenants" / "acme").exists()


def test_body_fields_cannot_set_the_role_user_or_another_tenant(client):
    response = _register(
        client,
        "founder@example.com",
        role="USER_ROLE_TENANT_ADMIN",
        user_id="chosen-user-id",
        tenant="p4-sec-victim",
    )

    assert response.status_code == 201
    body = response.json()
    assert body["role"] == "USER_ROLE_CONSUMER" and body["user_id"] != "chosen-user-id"
    claims = jwt.decode(
        _login(client, "founder@example.com").json()["access_token"],
        options={"verify_signature": False},
    )
    assert claims["role"] == "USER_ROLE_CONSUMER" and claims["tenant_id"] == TENANT


def test_a_refused_join_does_not_change_the_existing_members_access(client):
    assert _register(client, "victim@example.com").status_code == 201
    _register(client, "outsider@example.com", role="USER_ROLE_TENANT_ADMIN")

    claims = jwt.decode(
        _login(client, "victim@example.com").json()["access_token"],
        options={"verify_signature": False},
    )
    assert claims["tenant_id"] == TENANT and claims["role"] == "USER_ROLE_CONSUMER"


def _profile(tenant_id, n):
    return UserProfile(user_id=f"user-{n}", tenant_id=tenant_id, email=f"user{n}@example.com")


def _rows(tmp_path):
    conn = sqlite3.connect(str(tmp_path / "tenants" / "registry.db"))
    try:
        tenants = conn.execute("SELECT tenant_key, tenant_id FROM tenants").fetchall()
        users = [row[0] for row in conn.execute("SELECT user_id FROM users ORDER BY user_id")]
    finally:
        conn.close()
    return sorted(tenants), users


def _tenant_dirs(tmp_path):
    return sorted(p.name for p in (tmp_path / "tenants").iterdir() if p.is_dir())


def test_registration_writes_one_tenant_row_one_user_and_the_workspace(client, tmp_path):
    user_id = _register(client, "founder@example.com", tenant_id="Acme").json()["user_id"]

    assert _rows(tmp_path) == ([("acme", "Acme")], [user_id])
    assert (tmp_path / "tenants" / "Acme" / "users" / user_id / "state.json").exists()


def test_concurrent_case_variant_registrations_have_one_winner(tmp_path):
    provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
    # Create the registry first: connections that each switch a brand-new
    # database to WAL can see "database is locked", a pre-existing
    # behaviour of _registry_connection, not the race under test.
    assert provisioner.get_user_profile("nobody") is None
    spellings = ["Acme", "acme", "ACME", "aCmE", "AcMe", "acmE", "ACme", "acME"]
    results, start = {}, threading.Barrier(len(spellings))

    def register(n, spelling):
        start.wait()
        try:
            provisioner.register_user(_profile(spelling, n))
            results[n] = "won"
        except TenantAlreadyExists:
            results[n] = "refused"

    threads = [threading.Thread(target=register, args=item) for item in enumerate(spellings)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    [winner] = [n for n, result in results.items() if result == "won"]
    assert sorted(results.values()) == ["refused"] * 7 + ["won"]
    assert _rows(tmp_path) == ([("acme", spellings[winner])], [f"user-{winner}"])
    assert _tenant_dirs(tmp_path) == [spellings[winner]]


def _failing_workspace(provisioner, monkeypatch):
    """provision_workspace creates part of the workspace, then fails."""

    def partial(tenant_id, user_id):
        (provisioner._workspace_path(tenant_id, user_id) / "conversations").mkdir(parents=True)
        raise OSError("disk full")

    monkeypatch.setattr(provisioner, "provision_workspace", partial)


def test_a_failed_workspace_does_not_keep_the_tenant(client, tmp_path, monkeypatch):
    real_provision = service.provisioner.provision_workspace
    _failing_workspace(service.provisioner, monkeypatch)
    failing = TestClient(service.app, raise_server_exceptions=False)

    assert _register(failing, "first@example.com").status_code == 500
    assert _rows(tmp_path) == ([], [])
    assert _tenant_dirs(tmp_path) == []

    monkeypatch.setattr(service.provisioner, "provision_workspace", real_provision)
    assert _register(client, "second@example.com").status_code == 201
    assert _login(client, "second@example.com").status_code == 200
    assert _login(client, "first@example.com").status_code == 401


def test_a_workspace_that_cannot_be_removed_keeps_a_consistent_account(
    client, tmp_path, monkeypatch
):
    """The undo keeps the rows rather than leave a tenant directory with no
    member; login completes the workspace (provision_workspace is idempotent)."""
    real_provision = service.provisioner.provision_workspace
    _failing_workspace(service.provisioner, monkeypatch)
    monkeypatch.setattr(tenant_registration.shutil, "rmtree", lambda path, ignore_errors: None)
    failing = TestClient(service.app, raise_server_exceptions=False)

    assert _register(failing, "first@example.com").status_code == 500
    monkeypatch.setattr(service.provisioner, "provision_workspace", real_provision)
    [(key, _)], [user_id] = _rows(tmp_path)
    assert key == TENANT

    assert _login(client, "first@example.com").status_code == 200
    workspace = tmp_path / "tenants" / TENANT / "users" / user_id
    assert (workspace / "state.db").exists() and (workspace / "state.json").exists()
    assert _register(client, "second@example.com").status_code == 409


def test_data_written_meanwhile_survives_the_undo(tmp_path, monkeypatch):
    provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))

    def other_writer_then_fail(tenant_id, user_id):
        session = tmp_path / "tenants" / tenant_id / "atdp_trajectories" / "anonymous~s.json"
        session.parent.mkdir(parents=True)
        session.write_text("{}", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(provisioner, "provision_workspace", other_writer_then_fail)
    with pytest.raises(OSError):
        provisioner.register_user(_profile(TENANT, 1))

    assert _rows(tmp_path) == ([], [])
    assert (tmp_path / "tenants" / TENANT / "atdp_trajectories" / "anonymous~s.json").exists()
    with pytest.raises(TenantAlreadyExists):  # data with no member: an existing tenant
        provisioner.register_user(_profile(TENANT, 2))


def test_a_taken_email_rolls_back_the_tenant_claim(tmp_path):
    provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
    provisioner.register_user(_profile("first-tenant", 1))
    clash = UserProfile(user_id="user-2", tenant_id="second-tenant", email="user1@example.com")

    with pytest.raises(EmailAlreadyRegistered):
        provisioner.register_user(clash)

    assert _rows(tmp_path) == ([("first-tenant", "first-tenant")], ["user-1"])
    assert _tenant_dirs(tmp_path) == ["first-tenant"]


def test_a_registry_from_before_the_tenants_table_is_migrated(client, tmp_path):
    """A profile registered before the table, whose directory is gone, still
    owns its tenant in every spelling."""
    (tmp_path / "tenants").mkdir()
    conn = sqlite3.connect(str(tmp_path / "tenants" / "registry.db"))
    conn.execute(
        "CREATE TABLE users (user_id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL,"
        " profile_bytes BLOB NOT NULL)"
    )
    conn.execute(
        "INSERT INTO users VALUES (?, ?, ?)",
        ("legacy-user", "seed@example.com", _profile("Legacy", 0).SerializeToString()),
    )
    conn.commit()
    conn.close()

    for spelling in ("Legacy", "legacy"):
        assert _register(client, f"{spelling}@example.com", tenant_id=spelling).status_code == 409
    assert _rows(tmp_path) == ([("legacy", "Legacy")], ["legacy-user"])
