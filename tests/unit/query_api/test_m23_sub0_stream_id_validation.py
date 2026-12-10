# component: query_api_test_suite
# role: tenant_trajectory_id_validation_gate
# consumes: guardian/query_api/service.py, guardian/shared/query_pipeline.py,
#           guardian/shared/atdp_logger.py
# produces: pytest_results
# db_role: none

"""HERA-023-SUB-0: tenant_id and session_id become path segments of
memory/long_term/tenants/{tenant_id}/atdp_trajectories/{session_id}.json,
so POST /query/stream refuses any that don't match [A-Za-z0-9_-]{1,64}
with HTTP 400 before any SSE bytes, and writes nothing to disk."""

import shutil
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from guardian.query_api.service import app
from guardian.shared.anonymous_session import ANONYMOUS_SESSION_HEADER
from guardian.shared.atdp_paths import anonymous_records_dir, anonymous_trajectory_dir

LONG_TERM = Path(__file__).resolve().parents[3] / "memory" / "long_term"


@pytest.fixture
def tenant_id():
    """A unique, valid tenant whose real memory/long_term/tenants/ tree is
    removed afterward (QueryStreamRequest has no storage_dir override)."""
    tenant = f"m23-{uuid.uuid4().hex[:12]}"
    yield tenant
    tenant_dir = LONG_TERM / "tenants" / tenant
    if tenant_dir.exists():
        shutil.rmtree(tenant_dir)


@pytest.fixture
def client():
    return TestClient(app)


class TestQueryStreamRefusesUnsafeIds:
    # A blank session_id is no longer refused for an anonymous caller: it starts
    # a new session under an issued ID (P4-SEC F10b). test_p4_sec_f10b_anonymous_
    # session_ids.py covers that under tmp_path, and the 400 with a token.
    @pytest.mark.parametrize(
        "session_id", ["../escape", "a/b", "a\\b", "..", "has space", "x" * 65]
    )
    def test_invalid_session_id_is_400_and_nothing_is_written(self, client, tenant_id, session_id):
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": tenant_id, "session_id": session_id},
        )
        assert response.status_code == 400
        assert "detail" in response.json()
        assert not (LONG_TERM / "tenants" / tenant_id).exists()

    @pytest.mark.parametrize("bad_tenant", ["../escape", "a/b", "tenant.a", "x" * 65])
    def test_invalid_tenant_id_is_400_and_nothing_is_written(self, client, bad_tenant):
        session_id = f"m23-{uuid.uuid4().hex[:12]}"
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": bad_tenant, "session_id": session_id},
        )
        assert response.status_code == 400
        assert "detail" in response.json()
        assert list(LONG_TERM.rglob(f"{session_id}*")) == []

    def test_valid_ids_still_stream_into_the_anonymous_directory(self, client, tenant_id):
        """P4-SEC F10b: an anonymous turn's file is outside tenants/, so the
        named tenant's directory isn't created; it is named after the ID HERA
        issued (#4), returned in the response header."""
        session_id = f"m23-{uuid.uuid4().hex[:12]}"
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": tenant_id, "session_id": session_id},
        )
        issued = response.headers.get(ANONYMOUS_SESSION_HEADER, session_id)
        session_file = anonymous_trajectory_dir() / f"anonymous~{issued}.json"
        try:
            assert response.status_code == 200
            assert response.text.startswith("event: step\n")
            assert issued != session_id and session_file.is_file()
            assert not (LONG_TERM / "tenants" / tenant_id).exists()
        finally:
            session_file.unlink(missing_ok=True)
            (anonymous_records_dir() / f"trajectory_{issued}.jsonl").unlink(missing_ok=True)
