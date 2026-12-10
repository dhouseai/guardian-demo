# component: p4_security_test_suite
# role: query_stream_identity_boundary_verification_gate
# consumes: guardian/query_api/service.py, guardian/shared/query_stream_identity.py,
#           guardian/shared/query_pipeline.py, guardian/shared/auth_manager.py
# produces: pytest_results
# db_role: none

"""Phase 4 security workstream (P4-SEC-2), HERA-SEC-AUTHN-005..007 and
HERA-SEC-TENANT-001, through POST /query/stream.

A forged or revoked token must be refused (401) before the turn reads the
corpus or writes anything, whether it arrives as a Bearer header or as the
?token= fallback. An authenticated caller's tenant and user come from the
verified token only: identity fields in the body are ignored, so a caller
can't write into another tenant's tree or under another user's name.
Earlier tests cover a malformed and an expired token (test_m19) and
session ownership (test_p4_s5); these add forgery, revocation at this
route, and the body-identity override. Synthetic identities only."""

import json
import shutil
import time
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

import guardian.query_api.service as service
from guardian.query_api.service import app
from guardian.shared import query_pipeline
from guardian.shared.auth_manager import AuthManager
from guardian.shared.user_workspace_pb2 import CapabilityScope, UserProfile, UserRole
from guardian.shared.workspace_provisioner import WorkspaceProvisioner
from tests.unit.shared.test_p4_sec_token_verification import FORGERIES

TENANT, VICTIM_TENANT = "p4-sec-tenant", "p4-sec-victim-tenant"
USER, VICTIM_USER = "p4-sec-user", "p4-sec-victim-user"
TENANTS_ROOT = Path(__file__).resolve().parents[3] / "memory" / "long_term" / "tenants"


class SearchSpy:
    """Stands in for the corpus: counts reads, returns no evidence."""

    def __init__(self):
        self.queries = []

    def text_search(self, query, top_k=5):
        self.queries.append(query)
        return []


@pytest.fixture
def stream(monkeypatch, tmp_path):
    """(TestClient, AuthManager, SearchSpy) over query_api's real app; the
    two tenants' real trees are removed before and after."""
    auth = AuthManager(redis_client=fakeredis.FakeRedis())
    provisioner = WorkspaceProvisioner(base_dir=str(tmp_path / "registry"))
    now = int(time.time())
    provisioner.save_user_profile(  # retrieval only, server-side
        UserProfile(
            user_id=USER,
            tenant_id=TENANT,
            email="p4-sec@example.com",
            password_hash="unused",
            role=UserRole.USER_ROLE_CONSUMER,
            capabilities=CapabilityScope(permitted_tools=["text_search"], max_tokens_per_call=4000),
            created_at_unix=now,
            updated_at_unix=now,
            is_active=True,
        )
    )
    monkeypatch.setattr(service, "auth_manager", auth)
    monkeypatch.setattr(service, "provisioner", provisioner)
    spy = SearchSpy()
    monkeypatch.setattr(query_pipeline, "_search_engine", spy)
    for tenant in (TENANT, VICTIM_TENANT):
        shutil.rmtree(TENANTS_ROOT / tenant, ignore_errors=True)
    yield TestClient(app, raise_server_exceptions=False), auth, spy
    for tenant in (TENANT, VICTIM_TENANT):
        shutil.rmtree(TENANTS_ROOT / tenant, ignore_errors=True)


def post(client, token, session="p4-sec-s", via="header", body=None):
    json_body = {"query": "relativity", "session_id": session, **(body or {})}
    if via == "header":
        return client.post(
            "/query/stream", json=json_body, headers={"Authorization": f"Bearer {token}"}
        )
    return client.post(f"/query/stream?token={token}", json=json_body)


def assert_nothing_happened(spy):
    assert spy.queries == []  # the corpus was never read
    assert not (TENANTS_ROOT / TENANT).exists()
    assert not (TENANTS_ROOT / VICTIM_TENANT).exists()


@pytest.mark.parametrize("via", ["header", "query_string"])
@pytest.mark.parametrize("forge", FORGERIES.values(), ids=FORGERIES.keys())
def test_a_forged_token_is_401_before_anything_runs(stream, forge, via):
    client, auth, spy = stream
    response = post(client, forge(auth), via=via)
    assert response.status_code == 401
    assert_nothing_happened(spy)


@pytest.mark.parametrize("via", ["header", "query_string"])
def test_a_revoked_token_is_401_before_anything_runs(stream, via):
    client, auth, spy = stream
    token = auth.create_access_token(USER, TENANT, "USER_ROLE_CONSUMER")
    jti = auth.verify_access_token(token)["jti"]
    auth.blacklist_access_token(jti, ttl_seconds=600)
    response = post(client, token, via=via)
    assert response.status_code == 401
    assert_nothing_happened(spy)


def test_the_body_cannot_override_an_authenticated_identity(stream):
    """The body names another tenant, another user and an empty tool list;
    the turn runs as the token's tenant and user with the server-side
    tools (an empty list would be a 403), and nothing lands in the named
    tenant."""
    client, auth, spy = stream
    token = auth.create_access_token(USER, TENANT, "USER_ROLE_CONSUMER")
    body = {"tenant_id": VICTIM_TENANT, "user_id": VICTIM_USER, "permitted_tools": []}
    response = post(client, token, session="p4-sec-override", body=body)
    assert response.status_code == 200
    assert spy.queries == ["relativity"]
    assert not (TENANTS_ROOT / VICTIM_TENANT).exists()
    session_file = TENANTS_ROOT / TENANT / "atdp_trajectories" / "p4-sec-override.json"
    session = json.loads(session_file.read_text(encoding="utf-8"))
    assert session["user_id"] == USER
    user_dirs = {p.name for p in (TENANTS_ROOT / TENANT / "users").iterdir()}
    assert user_dirs == {USER}
