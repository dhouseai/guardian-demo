# component: query_api_test_suite
# role: rate_limiter_verification_gate
# consumes: guardian/query_api/service.py
# produces: pytest_unit_results
# db_role: none

import json

import pytest
from fastapi.testclient import TestClient

from guardian.query_api import service
from guardian.query_api.service import app
from guardian.shared.event_broker import SQLiteWALBroker


@pytest.fixture(autouse=True)
def reset_rate_limiter_state(monkeypatch):
    """Give every test a clean, fast, isolated rate-limit window."""
    monkeypatch.setattr(service, "_rate_windows", {})
    monkeypatch.setattr(service, "RATE_LIMIT_MAX", 3)
    monkeypatch.setattr(service, "RATE_LIMIT_WINDOW", 60)


@pytest.fixture
def clean_state(isolated_state_paths):
    """Seeds the isolated state.json (see conftest.py's autouse
    isolated_state_paths); no test in this file reads it back."""
    state_file, _temp_state_file = isolated_state_paths
    state_file.write_text(json.dumps({"execution_traces": []}))


@pytest.fixture
def client(clean_state, tmp_path, monkeypatch):
    """/ingest publishes to a tmp_path broker, not memory/long_term/events.db."""
    monkeypatch.setattr(service, "broker", SQLiteWALBroker(db_path=tmp_path / "events.db"))
    return TestClient(app)


def test_first_request_for_new_client_is_allowed_and_recorded():
    assert service._check_rate_limit("client_a") is True
    assert "client_a" in service._rate_windows
    assert len(service._rate_windows["client_a"]) == 1


def test_requests_up_to_max_are_allowed_then_next_is_rejected():
    for _ in range(service.RATE_LIMIT_MAX):
        assert service._check_rate_limit("client_b") is True
    assert service._check_rate_limit("client_b") is False


def test_different_clients_are_tracked_independently():
    for _ in range(service.RATE_LIMIT_MAX):
        assert service._check_rate_limit("client_c") is True
    assert service._check_rate_limit("client_c") is False
    # client_d has made zero requests and must not be affected by client_c
    assert service._check_rate_limit("client_d") is True


def test_expired_timestamps_are_pruned_and_do_not_count():
    # Seed a timestamp far outside the window (epoch 0).
    service._rate_windows["client_e"] = [0.0]
    # The expired entry must be pruned, the call allowed, and the fresh
    # timestamp recorded (list length back to exactly 1, not 2).
    assert service._check_rate_limit("client_e") is True
    assert len(service._rate_windows["client_e"]) == 1


def test_rate_limit_is_per_verified_caller_whatever_the_body_client_id(client):
    """P4-SEC F04 review: client_id is the caller's to choose, so one window
    per client_id let a caller escape the limit by changing it. /ingest is
    limited per verified caller (conftest's INGEST_CALLER here)."""
    for i in range(service.RATE_LIMIT_MAX):
        r = client.post("/ingest", json={"query": "SELECT 1", "client_id": f"logical_{i}"})
        assert r.status_code in (200, 202)
    r = client.post("/ingest", json={"query": "SELECT 1", "client_id": "logical_fresh"})
    assert r.status_code == 429
    assert list(service._rate_windows) == ["tenant-ingest/user-ingest"]  # one key per caller


def test_rate_limit_is_shared_across_varying_header_for_same_body_client_id(client):
    # Same logical client_id in the body, but a different (or missing)
    # x-client-id header on every call -- must still share one limit bucket.
    for i in range(service.RATE_LIMIT_MAX):
        r = client.post(
            "/ingest",
            json={"query": "SELECT 1", "client_id": "logical_client_c"},
            headers={"x-client-id": f"header-value-{i}"},
        )
        assert r.status_code in (200, 202)
    r = client.post(
        "/ingest",
        json={"query": "SELECT 1", "client_id": "logical_client_c"},
    )
    assert r.status_code == 429
