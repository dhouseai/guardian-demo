# component: query_api_test_suite
# role: state_persistence_verification_gate
# consumes: guardian/query_api/service.py
# produces: pytest_unit_results
# db_role: file_backed_json_read_write

import json

import pytest
from fastapi.testclient import TestClient

from guardian.query_api import service
from guardian.query_api.service import app
from guardian.shared import query_api_state

# isolated_state_paths is provided by conftest.py (autouse for this whole
# directory) — no local redefinition needed.


@pytest.fixture
def client(isolated_state_paths):
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200_when_state_file_valid(self, client, isolated_state_paths):
        state_file, _ = isolated_state_paths
        state_file.write_text(json.dumps({"execution_traces": []}))

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "healthy", "database": "accessible"}

    def test_health_creates_state_file_and_returns_200_when_missing(
        self, client, isolated_state_paths
    ):
        state_file, _ = isolated_state_paths
        assert not state_file.exists()

        response = client.get("/health")

        assert response.status_code == 200
        assert state_file.exists()

    def test_health_returns_503_when_state_file_corrupted(self, client, isolated_state_paths):
        state_file, _ = isolated_state_paths
        state_file.write_text("{not valid json")

        response = client.get("/health")

        assert response.status_code == 503
        assert response.json() == {"status": "unhealthy", "database": "inaccessible"}


class TestLoadStateResilience:
    def test_load_state_recovers_from_missing_file(self, isolated_state_paths):
        state_file, _ = isolated_state_paths
        assert not state_file.exists()

        result = service.load_state()

        assert state_file.exists()
        assert result["execution_traces"] == []
        assert result["component_states"] == {}

    def test_load_state_recovers_from_corrupted_file(self, isolated_state_paths):
        state_file, _ = isolated_state_paths
        state_file.write_text("not json at all {{{")

        result = service.load_state()

        assert result["execution_traces"] == []
        # the file on disk must now be valid JSON matching the fallback schema
        on_disk = json.loads(state_file.read_text())
        assert on_disk["execution_traces"] == []

    def test_fallback_state_does_not_share_mutable_state_across_calls(self, isolated_state_paths):
        """Each _empty_state() call must return independent objects — a
        module-level constant returned by reference (or via a shallow
        dict(...) copy) would let one caller's in-place mutation of
        execution_traces corrupt every future fallback for the rest of
        the process."""
        first = query_api_state._empty_state()
        first["execution_traces"].append({"leaked": True})

        second = query_api_state._empty_state()

        assert second["execution_traces"] == []


class TestSaveStateAtomicWrite:
    def test_save_state_round_trips_and_cleans_up_tmp_file(self, isolated_state_paths):
        state_file, temp_state_file = isolated_state_paths
        payload = {"execution_traces": [{"client_id": "x", "query": "y", "timestamp": "z"}]}

        service.save_state(payload)

        assert json.loads(state_file.read_text()) == payload
        assert not temp_state_file.exists()


class TestTruncateQuery:
    def test_truncate_query_leaves_short_string_unchanged(self):
        assert service.truncate_query("abc", max_length=10) == "abc"

    def test_truncate_query_leaves_exact_length_unchanged(self):
        assert service.truncate_query("abcde", max_length=5) == "abcde"

    def test_truncate_query_truncates_over_length_to_exact_max(self):
        assert service.truncate_query("abcdefghij", max_length=5) == "abcde"
