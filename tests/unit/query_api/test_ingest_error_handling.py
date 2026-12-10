# component: query_api_test_suite
# role: ingest_error_handling_verification_gate
# consumes: guardian/query_api/service.py
# produces: pytest_unit_results
# db_role: file_backed_json_read_write

import json

import pytest
from fastapi.testclient import TestClient

from guardian.query_api import service
from guardian.query_api.service import app


@pytest.fixture
def clean_state(isolated_state_paths):
    """Seeds the isolated state.json (see conftest.py's autouse
    isolated_state_paths); no test in this file reads it back."""
    state_file, _temp_state_file = isolated_state_paths
    state_file.write_text(json.dumps({"execution_traces": []}))


@pytest.fixture
def client(clean_state):
    return TestClient(app)


def test_ingest_returns_500_when_broker_publish_fails(client, monkeypatch):
    monkeypatch.setattr(service.broker, "publish_event", lambda *a, **k: False)

    response = client.post("/ingest", json={"query": "SELECT 1", "client_id": "test_client"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to publish ingestion event"


def test_ingest_succeeds_when_broker_publish_succeeds(client, monkeypatch):
    monkeypatch.setattr(service.broker, "publish_event", lambda *a, **k: True)

    response = client.post("/ingest", json={"query": "SELECT 1", "client_id": "test_client"})

    assert response.status_code in (200, 202)


def test_unhandled_exception_does_not_leak_internal_detail(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("super secret internal detail: /etc/some/path")

    monkeypatch.setattr(service, "save_state", boom)

    response = client.post("/ingest", json={"query": "SELECT 1", "client_id": "test_client"})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail == "Internal server error during ingestion"
    assert "secret" not in detail
    assert "/etc" not in detail


def test_validation_errors_still_return_their_own_specific_detail(client):
    response = client.post("/ingest", json={"query": "", "client_id": "test_client"})

    assert response.status_code == 400
    assert response.json()["detail"] == "Query must not be empty"
