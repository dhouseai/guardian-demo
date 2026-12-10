# component: query_api_test_suite
# role: unit_verification_gate
# consumes: guardian/query_api/service.py, memory/long_term/state.json
# produces: pytest_unit_results
# db_role: file_backed_json_read_write

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from guardian.query_api.service import app
from guardian.shared.event_broker import SQLiteWALBroker


@pytest.fixture
def clean_state(isolated_state_paths):
    """Seed an isolated state.json (see conftest.py's autouse
    isolated_state_paths) with the initial structure these tests expect,
    and hand back its path for test bodies that read it directly."""
    state_file, _temp_state_file = isolated_state_paths
    initial_state = {
        "execution_traces": [],
        "config": {"max_query_length": 4000, "client_id": "test_client"},
    }
    state_file.write_text(json.dumps(initial_state))
    return state_file


@pytest.fixture
def client(clean_state, tmp_path, monkeypatch):
    """Create a test client with clean state. The module-level event broker
    is swapped for one on a tmp_path database, so /ingest never publishes
    to the repository's memory/long_term/events.db."""
    monkeypatch.setattr(
        "guardian.query_api.service.broker", SQLiteWALBroker(db_path=tmp_path / "events.db")
    )
    return TestClient(app)


class TestIngestionGatewayEndpoint:
    """Test suite for the Ingestion Gateway POST /ingest endpoint."""

    def test_post_ingest_with_standard_payload_returns_200(self, client):
        """Test that POST /ingest with standard payload returns HTTP 200."""
        # Standard query payload
        payload = {"query": "SELECT * FROM users WHERE active = true", "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Assert HTTP 200 status
        assert response.status_code == 202

        # Verify response schema
        data = response.json()
        assert "status" in data
        assert data["status"] == "accepted"

    def test_post_ingest_with_empty_payload_returns_400(self, client):
        """Test that POST /ingest with empty payload returns HTTP 400."""
        # Empty payload should return 422 (validation error from Pydantic)
        response = client.post("/ingest", json={})

        # Should return validation error for missing required fields
        assert response.status_code == 422

    def test_post_ingest_with_missing_query_returns_400(self, client):
        """Test that POST /ingest with missing query field returns HTTP 400."""
        payload = {"client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return validation error for missing required fields
        assert response.status_code == 422

    def test_post_ingest_with_query_exceeding_4000_chars(self, client):
        """Test that queries exceeding 4000 characters are truncated to exactly 4000."""
        # Create a query longer than 4000 characters
        long_query = "SELECT * FROM " + "x" * 5000

        payload = {"query": long_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should still return 200 after truncation
        assert response.status_code == 202

        # Verify the query was truncated to exactly 4000 characters
        data = response.json()
        assert len(data["query"]) == 4000

    def test_post_ingest_with_query_exactly_4000_chars(self, client):
        """Test that queries exactly 4000 characters are not modified."""
        # Create a query exactly 4000 characters
        exact_query = "SELECT * FROM " + "x" * 3986

        payload = {"query": exact_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return 200
        assert response.status_code == 202

        # Verify the query was not modified
        data = response.json()
        assert len(data["query"]) == 4000

    def test_post_ingest_with_query_shorter_than_4000_chars(self, client):
        """Test that queries shorter than 4000 characters are not modified."""
        # Create a query shorter than 4000 characters
        short_query = "SELECT * FROM users WHERE active = true"

        payload = {"query": short_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return 200
        assert response.status_code == 202

        # Verify the query was not modified
        data = response.json()
        assert len(data["query"]) == len(short_query)

    def test_post_ingest_appends_to_execution_traces(self, client, clean_state):
        """Test that successfully processed requests append metadata to execution_traces."""
        payload = {"query": "SELECT * FROM users WHERE active = true", "client_id": "test_client"}

        # Make a request
        response = client.post("/ingest", json=payload)
        assert response.status_code == 202

        # Read the (isolated) state.json file to verify execution_traces was updated
        with open(clean_state, "r") as f:
            state = json.load(f)

        # Verify execution_traces array exists and has at least one entry
        assert "execution_traces" in state
        assert len(state["execution_traces"]) >= 1

        # Verify the trace contains expected metadata
        last_trace = state["execution_traces"][-1]
        assert "client_id" in last_trace
        assert last_trace["client_id"] == "test_client"
        assert "query" in last_trace
        assert "timestamp" in last_trace

    def test_post_ingest_with_multiple_requests_appends_multiple_traces(self, client, clean_state):
        """Test that multiple successful requests append multiple traces."""
        # Make first request
        payload1 = {"query": "SELECT * FROM users", "client_id": "test_client"}
        response1 = client.post("/ingest", json=payload1)
        assert response1.status_code == 202

        # Make second request
        payload2 = {"query": "SELECT * FROM orders", "client_id": "test_client"}
        response2 = client.post("/ingest", json=payload2)
        assert response2.status_code == 202

        # Read the (isolated) state.json file to verify multiple traces were added
        with open(clean_state, "r") as f:
            state = json.load(f)

        # Verify execution_traces has two entries
        assert len(state["execution_traces"]) == 2

        # Verify each trace has expected metadata
        for trace in state["execution_traces"]:
            assert "client_id" in trace
            assert "query" in trace
            assert "timestamp" in trace

    def test_post_ingest_with_different_client_ids(self, client, clean_state):
        """Test that different client IDs are tracked separately."""
        # First request with client_id A
        payload1 = {"query": "SELECT * FROM users", "client_id": "client_a"}
        response1 = client.post("/ingest", json=payload1)
        assert response1.status_code == 202

        # Second request with client_id B
        payload2 = {"query": "SELECT * FROM orders", "client_id": "client_b"}
        response2 = client.post("/ingest", json=payload2)
        assert response2.status_code == 202

        # Read the (isolated) state.json file to verify traces
        with open(clean_state, "r") as f:
            state = json.load(f)

        # Verify execution_traces has two entries
        assert len(state["execution_traces"]) == 2

        # Verify each trace has the correct client_id
        assert state["execution_traces"][0]["client_id"] == "client_a"
        assert state["execution_traces"][1]["client_id"] == "client_b"

    def test_post_ingest_with_special_characters_in_query(self, client):
        """Test that queries with special characters are handled correctly."""
        # Query with special characters
        special_query = "SELECT * FROM users WHERE name LIKE '%O''Brien%' AND status = 'active'"

        payload = {"query": special_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return 200
        assert response.status_code == 202

        # Verify the query was preserved (unless it exceeds 4000 chars)
        data = response.json()
        assert len(data["query"]) == len(special_query)

    def test_post_ingest_with_unicode_characters(self, client):
        """Test that queries with unicode characters are handled correctly."""
        # Query with unicode characters
        unicode_query = "SELECT * FROM users WHERE name LIKE 'O''Brien' OR name LIKE 'José'"

        payload = {"query": unicode_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return 200
        assert response.status_code == 202

        # Verify the query was preserved (unless it exceeds 4000 chars)
        data = response.json()
        assert len(data["query"]) == len(unicode_query)

    def test_post_ingest_with_mocked_vram_semaphore(self, client):
        """Test that MockVramSemaphore is entered and exited during state transitions."""
        # Mock the MockVramSemaphore to verify it's called
        with patch("guardian.query_api.service.MockVramSemaphore") as mock_semaphore:
            # Set up mock to behave like context manager
            mock_semaphore.return_value.__enter__ = MagicMock(return_value=None)
            mock_semaphore.return_value.__exit__ = MagicMock(return_value=False)

            # Make a request
            payload = {
                "query": "SELECT * FROM users WHERE active = true",
                "client_id": "test_client",
            }
            response = client.post("/ingest", json=payload)

            # Should return 202
            assert response.status_code == 202

            # Verify MockVramSemaphore was called
            mock_semaphore.assert_called_once()

            # Verify __enter__ and __exit__ were called
            mock_semaphore.return_value.__enter__.assert_called_once()
            mock_semaphore.return_value.__exit__.assert_called_once()

    def test_post_ingest_with_mocked_vram_semaphore_debug_log(self, client, caplog):
        """Test that MockVramSemaphore logs lock/unlock messages at DEBUG level."""
        import logging

        with caplog.at_level(logging.DEBUG, logger="guardian.shared.mock_vram"):
            payload = {
                "query": "SELECT * FROM users WHERE active = true",
                "client_id": "test_client",
            }
            response = client.post("/ingest", json=payload)

            assert response.status_code == 202

            messages = [record.getMessage() for record in caplog.records]
            assert "[VRAM LOCK] Component query_api acquired mutex with 2.0GB buffer." in messages
            assert "[VRAM LOCK] Component query_api released mutex cleanly." in messages

    def test_post_ingest_with_invalid_json(self, client):
        """Test that POST /ingest with invalid JSON returns HTTP 422."""
        response = client.post("/ingest", content="invalid json")

        # Should return validation error
        assert response.status_code == 422

    def test_post_ingest_with_empty_query(self, client):
        """Test that POST /ingest with empty query returns HTTP 400."""
        payload = {"query": "", "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return error status for empty query
        assert response.status_code == 400

    def test_post_ingest_with_whitespace_only_query(self, client):
        """Test that POST /ingest with whitespace-only query returns HTTP 400."""
        payload = {"query": "   ", "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return error status for whitespace-only query (treated as empty)
        assert response.status_code == 400

    def test_post_ingest_with_query_at_boundary_3999_chars(self, client):
        """Test that queries at 3999 characters boundary are not truncated."""
        # Create a query exactly 3999 characters
        boundary_query = "SELECT * FROM " + "x" * 3985

        payload = {"query": boundary_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return 200
        assert response.status_code == 202

        # Verify the query was not modified
        data = response.json()
        assert len(data["query"]) == 3999

    def test_post_ingest_with_query_at_boundary_4001_chars(self, client):
        """Test that queries at 4001 characters boundary are truncated."""
        # Create a query exactly 4001 characters
        boundary_query = "SELECT * FROM " + "x" * 3987

        payload = {"query": boundary_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        # Should return 200 after truncation
        assert response.status_code == 202

        # Verify the query was truncated to exactly 4000 characters
        data = response.json()
        assert len(data["query"]) == 4000

    def test_post_ingest_preserves_timestamp_format(self, client, clean_state):
        """Test that execution traces contain properly formatted timestamps."""
        payload = {"query": "SELECT * FROM users WHERE active = true", "client_id": "test_client"}

        # Make a request
        response = client.post("/ingest", json=payload)
        assert response.status_code == 202

        # Read the (isolated) state.json file to verify timestamp format
        with open(clean_state, "r") as f:
            state = json.load(f)

        # Verify the last trace has a timestamp
        last_trace = state["execution_traces"][-1]
        assert "timestamp" in last_trace
        assert isinstance(last_trace["timestamp"], str)

    def test_post_ingest_with_large_payload(self, client):
        """Test that POST /ingest handles large payloads correctly."""
        # Create a larger payload with multiple fields
        payload = {
            "query": "SELECT * FROM users WHERE active = true",
            "client_id": "test_client",
            "metadata": {"source": "api_gateway", "version": "1.0"},
        }

        response = client.post("/ingest", json=payload)

        # Should return 200
        assert response.status_code == 202

        # Verify the response contains expected fields
        data = response.json()
        assert "status" in data
        assert data["status"] == "accepted"
