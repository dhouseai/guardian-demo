# component: auth_api_test_suite
# role: gateway_http_verification_gate
# consumes: guardian/auth_api/service.py
# produces: pytest_results
# db_role: none

"""HTTP-level tests for the Milestone 16 Auth & Workspace Gateway
(HERA-016-SUB-3): /auth/register, /auth/token, /auth/refresh,
/auth/revoke, /workspaces/me."""

from guardian.auth_api import service

REGISTER_PAYLOAD = {
    "email": "user@example.com",
    "password": "CorrectHorseBatteryStaple123!",
    "tenant_id": "tenant_1",
}


def _register(client, payload=None):
    return client.post("/auth/register", json=payload or REGISTER_PAYLOAD)


def _login(client):
    return client.post(
        "/auth/token",
        json={"email": REGISTER_PAYLOAD["email"], "password": REGISTER_PAYLOAD["password"]},
    )


class TestRegister:
    def test_register_returns_201_with_user_summary(self, client):
        response = _register(client)
        assert response.status_code == 201
        body = response.json()
        assert body["email"] == REGISTER_PAYLOAD["email"]
        assert body["tenant_id"] == REGISTER_PAYLOAD["tenant_id"]
        assert body["role"] == "USER_ROLE_CONSUMER"
        assert body["user_id"]

    def test_registration_grants_the_same_tool_name_the_query_pipeline_checks_for(self, client):
        """Regression guard: this endpoint used to seed a new user's
        capabilities with permitted_tools=["search"], but
        guardian/shared/query_pipeline.py's actual AgenticDataProxy capability
        gate checks for "text_search" (its action_payload/
        _DEFAULT_PERMITTED_TOOLS both use that exact name). The mismatch
        meant every normally-registered user got 403'd on their very
        first authenticated /query/stream call."""
        _register(client)
        profile = service.provisioner.get_user_profile_by_email(REGISTER_PAYLOAD["email"])
        assert "text_search" in profile.capabilities.permitted_tools

    def test_register_rejects_duplicate_email(self, client):
        _register(client)
        response = _register(client)
        assert response.status_code == 400

    def test_register_rejects_password_under_min_length(self, client):
        payload = {**REGISTER_PAYLOAD, "password": "short"}
        response = _register(client, payload)
        assert response.status_code == 422


class TestToken:
    def test_token_returns_access_token_and_sets_refresh_cookie(self, client):
        _register(client)
        response = _login(client)
        assert response.status_code == 200
        assert response.json()["token_type"] == "Bearer"
        assert response.json()["expires_in"] == 900
        assert "refresh_token" in response.cookies

    def test_token_rejects_wrong_password(self, client):
        _register(client)
        response = client.post(
            "/auth/token",
            json={"email": REGISTER_PAYLOAD["email"], "password": "WrongPassword123!"},
        )
        assert response.status_code == 401

    def test_token_rejects_unknown_email(self, client):
        response = client.post(
            "/auth/token", json={"email": "nobody@example.com", "password": "whatever12345"}
        )
        assert response.status_code == 401


class TestRefresh:
    def test_refresh_issues_a_new_access_token_from_the_cookie(self, client):
        _register(client)
        login_response = _login(client)

        refresh_response = client.post("/auth/refresh")
        assert refresh_response.status_code == 200
        assert refresh_response.json()["access_token"] != login_response.json()["access_token"]

    def test_refresh_without_a_cookie_returns_401(self, client):
        response = client.post("/auth/refresh")
        assert response.status_code == 401


class TestRevoke:
    def test_revoke_invalidates_the_refresh_cookie(self, client):
        _register(client)
        login_response = _login(client)
        access_token = login_response.json()["access_token"]

        revoke_response = client.post(
            "/auth/revoke", headers={"Authorization": f"Bearer {access_token}"}
        )
        assert revoke_response.status_code == 200

        refresh_response = client.post("/auth/refresh")
        assert refresh_response.status_code == 401

    def test_revoke_invalidates_the_access_token_itself(self, client):
        _register(client)
        login_response = _login(client)
        access_token = login_response.json()["access_token"]

        client.post("/auth/revoke", headers={"Authorization": f"Bearer {access_token}"})

        workspace_response = client.get(
            "/workspaces/me", headers={"Authorization": f"Bearer {access_token}"}
        )
        assert workspace_response.status_code == 401

    def test_revoke_without_bearer_token_returns_401(self, client):
        response = client.post("/auth/revoke")
        assert response.status_code == 401


class TestWorkspacesMe:
    def test_workspaces_me_requires_a_bearer_token(self, client):
        response = client.get("/workspaces/me")
        assert response.status_code == 401

    def test_workspaces_me_returns_state_for_the_authenticated_user(self, client):
        register_response = _register(client)
        access_token = _login(client).json()["access_token"]

        response = client.get("/workspaces/me", headers={"Authorization": f"Bearer {access_token}"})
        assert response.status_code == 200
        body = response.json()
        assert body["user_id"] == register_response.json()["user_id"]
        assert body["tenant_id"] == REGISTER_PAYLOAD["tenant_id"]
        assert body["workspace_path"]
        # Phase 4 P4-1: a new user may also summarize (the governed worker hop).
        assert body["permitted_tools"] == ["text_search", "summarize"]


class TestMemoryEndpoints:
    def _authenticated_headers(self, client):
        _register(client)
        access_token = _login(client).json()["access_token"]
        return {"Authorization": f"Bearer {access_token}"}

    def test_memory_profile_requires_a_bearer_token(self, client):
        assert client.get("/memory/profile").status_code == 401

    def test_memory_profile_returns_empty_string_for_a_brand_new_user(self, client):
        headers = self._authenticated_headers(client)
        response = client.get("/memory/profile", headers=headers)
        assert response.status_code == 200
        assert response.json() == {"profile": ""}

    def test_memory_topics_requires_a_bearer_token(self, client):
        assert client.get("/memory/topics").status_code == 401

    def test_memory_topics_returns_empty_dict_for_a_brand_new_user(self, client):
        headers = self._authenticated_headers(client)
        response = client.get("/memory/topics", headers=headers)
        assert response.status_code == 200
        assert response.json() == {"topics": {}}

    def test_memory_records_requires_a_bearer_token(self, client):
        assert client.get("/memory/records").status_code == 401

    def test_memory_records_returns_empty_list_for_a_brand_new_user(self, client):
        headers = self._authenticated_headers(client)
        response = client.get("/memory/records", headers=headers)
        assert response.status_code == 200
        assert response.json() == {"records": []}

    def test_memory_purge_requires_a_bearer_token(self, client):
        response = client.request("DELETE", "/memory/purge", json={"purge_all": True})
        assert response.status_code == 401

    def test_memory_purge_all_returns_zero_for_a_brand_new_user(self, client):
        headers = self._authenticated_headers(client)
        response = client.request("DELETE", "/memory/purge", headers=headers, json={"purge_all": True})
        assert response.status_code == 200
        assert response.json() == {"purged_count": 0}
