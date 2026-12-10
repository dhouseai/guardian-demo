# component: query_api_test_suite
# role: state_concurrency_verification_gate
# consumes: guardian/query_api/service.py, memory/long_term/state.json
# produces: pytest_unit_results
# db_role: file_backed_json_read_write

import json
import threading

import pytest
from fastapi.testclient import TestClient

from guardian.query_api.service import app
from guardian.shared.event_broker import SQLiteWALBroker


@pytest.fixture
def clean_state(isolated_state_paths):
    """Seeds the isolated state.json (see conftest.py's autouse
    isolated_state_paths) and hands back its path for the test body to
    read the final execution_traces count from."""
    state_file, _temp_state_file = isolated_state_paths
    state_file.write_text(json.dumps({"execution_traces": []}))
    return state_file


@pytest.fixture
def client(clean_state, tmp_path, monkeypatch):
    """/ingest publishes to a tmp_path broker, not memory/long_term/events.db."""
    monkeypatch.setattr(
        "guardian.query_api.service.broker", SQLiteWALBroker(db_path=tmp_path / "events.db")
    )
    return TestClient(app)


def test_concurrent_ingests_do_not_lose_execution_traces(client, clean_state, monkeypatch):
    """Firing many /ingest requests concurrently must not lose updates."""
    num_requests = 25
    # P4-SEC F04 review: /ingest is limited per verified caller, and these all
    # come from conftest's one caller; this test is about state, not the limit.
    monkeypatch.setattr("guardian.query_api.service.RATE_LIMIT_MAX", num_requests)
    status_codes = []
    lock = threading.Lock()

    def send(i):
        response = client.post(
            "/ingest",
            json={"query": f"SELECT {i}", "client_id": f"client_{i}"},
        )
        with lock:
            status_codes.append(response.status_code)

    threads = [threading.Thread(target=send, args=(i,)) for i in range(num_requests)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert len(status_codes) == num_requests
    assert all(code in (200, 202) for code in status_codes)

    with open(clean_state, "r") as f:
        state = json.load(f)

    assert len(state["execution_traces"]) == num_requests
