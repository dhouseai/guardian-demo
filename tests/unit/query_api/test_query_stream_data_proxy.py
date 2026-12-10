# component: query_api_test_suite
# role: milestone_17_gateway_wiring_verification_gate
# consumes: guardian/query_api/service.py, guardian/shared/query_pipeline.py,
#           guardian/shared/data_proxy.py
# produces: pytest_results
# db_role: none

"""HERA-017-SUB-3: verifies POST /query/stream routes through
AgenticDataProxy (capability gate -> HTTP 403 before any SSE bytes; a
permitted call still returns the same SSE contract as before)."""

import pytest
from fastapi.testclient import TestClient

from guardian.query_api.service import app
from guardian.shared import atdp_paths

TENANT_ID = "m17-test-tenant"
SESSION_ID = "m17-test-session"


@pytest.fixture
def long_term(tmp_path, monkeypatch):
    """QueryStreamRequest has no storage_dir override, so an anonymous
    turn's ATDP session file and data-proxy records go under
    atdp_paths.DEFAULT_LONG_TERM_DIR (P4-SEC F10b: {long_term}/anonymous/).
    Point it at tmp_path so these HTTP calls write nothing to the
    repository's memory/long_term."""
    long_term = tmp_path / "memory" / "long_term"
    monkeypatch.setattr(atdp_paths, "DEFAULT_LONG_TERM_DIR", long_term)
    return long_term


@pytest.fixture
def client(long_term):
    return TestClient(app)


class TestQueryStreamDataProxyWiring:
    def test_permitted_tool_call_still_returns_the_sse_stream(self, client, long_term):
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": TENANT_ID, "session_id": SESSION_ID},
        )
        assert response.status_code == 200
        assert response.text.startswith("event: step\n")
        assert "\ndata: " in response.text
        sessions = long_term / "anonymous" / "sessions"
        assert len(list(sessions.glob("anonymous~*.json"))) == 1, (
            "expected the anonymous turn's session file under the isolated root"
        )

    def test_unpermitted_tool_returns_403_before_any_sse_bytes(self, client):
        response = client.post(
            "/query/stream",
            json={
                "query": "relativity",
                "tenant_id": TENANT_ID,
                "session_id": SESSION_ID,
                "permitted_tools": ["some_other_tool"],
            },
        )
        assert response.status_code == 403
        assert "detail" in response.json()
