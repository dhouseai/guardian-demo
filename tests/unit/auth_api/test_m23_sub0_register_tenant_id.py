# component: auth_api_test_suite
# role: tenant_id_registration_gate
# consumes: guardian/auth_api/service.py, guardian/shared/atdp_logger.py,
#           guardian/shared/workspace_provisioner.py
# produces: pytest_results
# db_role: none

"""HERA-023-SUB-0: tenant_id becomes a path segment of the tenant's ATDP
session directory, and /query/stream refuses any tenant_id outside
[A-Za-z0-9_-]{1,64} or equal to a Windows device name. /auth/register
applies the same rule (422), so no user can be registered into a tenant
that could never stream. It also refuses (409) a tenant_id that differs
only by case from an existing tenant: on a case-insensitive filesystem the
two would share one directory, including their session files. Since P4-SEC
F01 it refuses (409) an existing tenant in the same spelling too."""

import pytest


def _register(client, tenant_id, email="user@example.com"):
    return client.post(
        "/auth/register",
        json={"email": email, "password": "correct horse battery", "tenant_id": tenant_id},
    )


@pytest.mark.parametrize(
    "tenant_id",
    ["acme.com", "Acme Corp", "../escape", "a/b", "", "x" * 65, "NUL", "con", "Com1"],
)
def test_unsafe_tenant_id_is_refused(client, tenant_id):
    response = _register(client, tenant_id)

    assert response.status_code == 422


@pytest.mark.parametrize("tenant_id", ["acme", "Acme_Corp-2", "x" * 64])
def test_safe_tenant_id_is_accepted(client, tenant_id):
    response = _register(client, tenant_id)

    assert response.status_code == 201


def test_tenant_id_differing_only_by_case_is_refused(client):
    assert _register(client, "Acme", email="first@example.com").status_code == 201

    response = _register(client, "acme", email="second@example.com")

    assert response.status_code == 409
    assert "Acme" in response.json()["detail"]


def test_joining_an_existing_tenant_with_the_same_spelling_is_refused(client):
    """P4-SEC F01 replaces the open join this test used to assert: a
    tenant's ID is no authority to join it (see test_p4_sec_f01_*)."""
    assert _register(client, "Acme", email="first@example.com").status_code == 201

    assert _register(client, "Acme", email="second@example.com").status_code == 409


def test_case_variant_of_a_tenant_with_only_session_data_is_refused(client, tmp_path):
    """A tenant can exist on disk before anyone registers into it, e.g.
    migrated ATDP sessions (tenants/{tenant}/atdp_trajectories/)."""
    # conftest roots the provisioner (its long_term dir) at tmp_path.
    (tmp_path / "tenants" / "Legacy" / "atdp_trajectories").mkdir(parents=True)

    assert _register(client, "legacy").status_code == 409
