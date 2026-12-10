# component: query_api_test_suite
# role: async_unit_verification_gate
# consumes: guardian/query_api/service.py, guardian/shared/event_broker.py
# produces: pytest_async_unit_results
# db_role: concurrent_sqlite_wal_read_write

"""
Comprehensive pytest verification suite for the Hera Ingestion Gateway.
Tests database isolation, gateway ingress, query truncation, Protobuf/SQLite
integration, and concurrency safety.
"""

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from guardian.query_api.service import app
from guardian.shared.event_pb2 import QueryIngestedEvent

CANONICAL_EVENTS_DB = Path(__file__).resolve().parents[3] / "memory" / "long_term" / "events.db"


def _fingerprint(db_path: Path) -> list:
    """Read-only (size, mtime_ns, sha256) of a SQLite file and its WAL;
    None for a file that doesn't exist."""
    prints = []
    for path in (db_path, db_path.with_name(db_path.name + "-wal")):
        if not path.exists():
            prints.append(None)
            continue
        stat = path.stat()
        prints.append(
            (stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        )
    return prints


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db_path(tmp_path):
    """Provide an isolated temporary database path for each test."""
    db_file = tmp_path / "test_events.db"
    return db_file


@pytest.fixture
def isolated_wal_broker(temp_db_path):
    """Create a fresh SQLiteWALBroker instance pointing at a temp DB.

    The broker is initialized with WAL journal mode and an empty events_log table,
    then patched onto the module-level reference so tests can exercise the real broker
    without touching the canonical events.db file.
    """
    from guardian.shared.event_broker import SQLiteWALBroker

    # Constructed on the temp path directly: a default-path broker would
    # open (and initialise) the canonical events.db before any override.
    broker = SQLiteWALBroker(db_path=temp_db_path)

    # Ensure WAL mode and table exist on the temp database
    conn = sqlite3.connect(str(temp_db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events_log (
            event_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            payload BLOB,
            timestamp TEXT NOT NULL,
            status TEXT DEFAULT 'PENDING'
        )
    """)
    conn.commit()
    conn.close()

    # Force physical DB initialization so the file exists on disk before any test asserts it
    broker.publish_event("init_id", "INIT", b"setup")

    yield broker

    # Teardown:
    # 1. Close any connections inside the broker if open
    if hasattr(broker, "close"):
        broker.close()
    # 2. Force garbage collection to release open file handles
    import gc
    import time

    gc.collect()
    # 3. Retry loop to handle Windows mandatory locking release latency
    temp_files = [
        temp_db_path,
        temp_db_path.with_suffix(".db-wal"),
        temp_db_path.with_suffix(".db-shm"),
    ]
    for temp_file in temp_files:
        if temp_file.exists():
            for _i in range(5):
                try:
                    temp_file.unlink()
                    break
                except PermissionError:
                    time.sleep(0.1)


@pytest.fixture
def patched_broker(isolated_wal_broker, monkeypatch):
    """Redirect the already-constructed module-level broker singleton to
    the isolated temp-DB broker, since service.py only calls
    SQLiteWALBroker() once at import time -- patching the class itself
    has no effect on that already-existing instance."""
    monkeypatch.setattr("guardian.query_api.service.broker", isolated_wal_broker)
    yield


@pytest.fixture
def client(patched_broker):
    """Create a FastAPI test client backed by the isolated WAL broker."""
    return TestClient(app)


@pytest.fixture(autouse=True)
def clean_state_json(isolated_state_paths):
    """Seeds the isolated state.json (see conftest.py's autouse
    isolated_state_paths) with an empty execution_traces list; no test in
    this file reads the file back, so nothing further is needed."""
    state_file, _temp_state_file = isolated_state_paths
    state_file.write_text(json.dumps({"execution_traces": []}))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDatabaseIsolation:
    """Verify that each test operates against an isolated database."""

    def test_temp_db_is_created_and_removed(self, isolated_wal_broker):
        """The temporary database file should exist after fixture setup."""
        assert isolated_wal_broker._db_path.exists()

    def test_no_canonical_db_contamination(self, client, temp_db_path):
        """An /ingest publish lands in the isolated database and leaves the
        canonical events.db (which may hold real data) byte-for-byte
        unchanged. The canonical files are only stat-ed and read."""
        canonical = CANONICAL_EVENTS_DB
        before = _fingerprint(canonical)

        response = client.post(
            "/ingest", json={"query": "canonical-isolation-probe", "client_id": "test_client"}
        )

        assert response.status_code == 202
        conn = sqlite3.connect(str(temp_db_path))
        try:
            payloads = [
                row[0]
                for row in conn.execute(
                    "SELECT payload FROM events_log WHERE event_type = 'QUERY_INGESTED'"
                )
            ]
        finally:
            conn.close()
        assert len(payloads) == 1, "expected the publish in the isolated database"
        event = QueryIngestedEvent()
        event.ParseFromString(payloads[0])
        assert event.raw_query == "canonical-isolation-probe"
        assert _fingerprint(canonical) == before, "canonical events.db was modified"


class TestGatewayIngress:
    """Assert that POST /ingest returns HTTP 202 with the expected payload."""

    def test_post_ingest_returns_202_accepted(self, client):
        """POST /ingest should return HTTP 202 (Accepted) immediately."""
        payload = {"query": "SELECT * FROM users WHERE active = true", "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        assert response.status_code == 202

        data = response.json()
        assert data["status"] == "accepted"
        assert "query_id" in data
        assert isinstance(data["query_id"], str)
        assert len(data["query_id"]) > 0


class TestQueryTruncation:
    """Assert that queries exceeding 4000 characters are truncated to L_obs=4000."""

    def test_query_truncated_to_exactly_4000_chars(self, client):
        """A query longer than 4000 characters must be truncated to exactly 4000."""
        long_query = "SELECT * FROM " + "x" * 5000

        payload = {"query": long_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        assert response.status_code == 202

        data = response.json()
        assert len(data["query"]) == 4000

    def test_query_at_boundary_not_truncated(self, client):
        """A query exactly 4000 characters should be preserved unchanged."""
        exact_query = "SELECT * FROM " + "x" * 3986

        payload = {"query": exact_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        assert response.status_code == 202

        data = response.json()
        assert len(data["query"]) == 4000

    def test_query_one_over_boundary_is_truncated(self, client):
        """A query at 4001 characters must be truncated to exactly 4000."""
        boundary_query = "SELECT * FROM " + "x" * 3987

        payload = {"query": boundary_query, "client_id": "test_client"}

        response = client.post("/ingest", json=payload)

        assert response.status_code == 202

        data = response.json()
        assert len(data["query"]) == 4000


class TestProtobufAndSqliteIntegration:
    """Assert that the gateway serializes queries into Protobuf events and
    persists them in SQLite via the WAL broker."""

    def test_event_published_to_sqlite_with_serialized_payload(self, client, isolated_wal_broker):
        """The gateway should publish a QueryIngestedEvent to the events_log
        table with a payload matching the serialized Protobuf message."""

        query = "SELECT * FROM users WHERE active = true"
        client_id = "test_client"
        payload = {"query": query, "client_id": client_id}

        response = client.post("/ingest", json=payload)
        assert response.status_code == 202

        data = response.json()

        # Build the expected Protobuf message using the real generated class,
        # matching event.proto's field layout (query_id, client_id, raw_query,
        # timestamp, and P4-SEC F04's verified caller: conftest's INGEST_CALLER).
        expected_payload = QueryIngestedEvent(
            query_id=data["query_id"],
            client_id=data["client_id"],
            raw_query=data["query"],
            timestamp=data["timestamp"],
            tenant_id="tenant-ingest",
            user_id="user-ingest",
        ).SerializeToString()

        # Verify the record exists in events_log with matching payload
        conn = sqlite3.connect(str(isolated_wal_broker._db_path))
        try:
            cursor = conn.execute(
                "SELECT payload FROM events_log WHERE event_type = 'QUERY_INGESTED'"
            )
            row = cursor.fetchone()
            assert row is not None, "No QUERY_INGESTED event found in events_log"
            assert row[0] == expected_payload, (
                f"Payload mismatch. Expected {len(expected_payload)} bytes, got {len(row[0])} bytes"
            )
        finally:
            conn.close()

    def test_multiple_events_serialized_correctly(self, client, isolated_wal_broker):
        """Multiple events should each be serialized independently and stored."""

        queries = ["SELECT 1", "SELECT 2", "SELECT 3"]

        for q in queries:
            payload = {"query": q, "client_id": "test_client"}
            response = client.post("/ingest", json=payload)
            assert response.status_code == 202

        # Verify all three events are in the database
        conn = sqlite3.connect(str(isolated_wal_broker._db_path))
        try:
            cursor = conn.execute(
                "SELECT COUNT(*) FROM events_log WHERE event_type = 'QUERY_INGESTED'"
            )
            count = cursor.fetchone()[0]
            assert count == 3, f"Expected 3 events, found {count}"
        finally:
            conn.close()


class TestConcurrency:
    """Assert that SQLite WAL mode performs parallel operations without
    raising locking exceptions."""

    def test_concurrent_writes_via_wal_broker(self, isolated_wal_broker):
        """Multiple threads writing events concurrently should all succeed
        without SQLite locking errors."""

        num_threads = 10
        events_per_thread = 5
        total_events = num_threads * events_per_thread
        success_count = [0]
        error_count = [0]
        lock = threading.Lock()

        def writer(thread_id):
            try:
                for i in range(events_per_thread):
                    event_id = f"thread_{thread_id}_event_{i}"
                    result = isolated_wal_broker.publish_event(
                        event_id, "CONCURRENCY_TEST", b"payload_data"
                    )
                    with lock:
                        if result:
                            success_count[0] += 1
                        else:
                            error_count[0] += 1
            except sqlite3.OperationalError:
                with lock:
                    error_count[0] += 1
                    raise

        threads = []
        for tid in range(num_threads):
            t = threading.Thread(target=writer, args=(tid,))
            threads.append(t)

        # Launch all threads concurrently
        for t in threads:
            t.start()

        # Wait for all threads to complete
        for t in threads:
            t.join(timeout=30)

        assert success_count[0] == total_events, (
            f"Expected {total_events} successful writes, got {success_count[0]}"
        )
        assert error_count[0] == 0, (
            f"WAL concurrency test failed with {error_count[0]} locking errors"
        )

    def test_concurrent_reads_and_writes(self, isolated_wal_broker):
        """Concurrent reads and writes should not cause deadlocks or errors."""

        num_readers = 5
        num_writers = 5
        num_iterations = 20
        success_count = [0]
        error_count = [0]
        lock = threading.Lock()

        def reader():
            try:
                for _ in range(num_iterations):
                    isolated_wal_broker.consume_pending_events("CONCURRENCY_TEST")
                    with lock:
                        success_count[0] += 1
            except sqlite3.OperationalError:
                with lock:
                    error_count[0] += 1
                    raise

        def writer():
            try:
                for i in range(num_iterations):
                    event_id = f"rw_thread_{i}"
                    result = isolated_wal_broker.publish_event(
                        event_id, "CONCURRENCY_TEST", b"read_write_payload"
                    )
                    with lock:
                        if result:
                            success_count[0] += 1
            except sqlite3.OperationalError:
                with lock:
                    error_count[0] += 1
                    raise

        threads = []
        for _ in range(num_readers):
            threads.append(threading.Thread(target=reader))
        for _ in range(num_writers):
            threads.append(threading.Thread(target=writer))

        for t in threads:
            t.start()

        for t in threads:
            t.join(timeout=30)

        assert success_count[0] > 0, "No successful operations completed"
        assert error_count[0] == 0, (
            f"Read/write concurrency test failed with {error_count[0]} locking errors"
        )


class TestEventCorrelation:
    """Assert that the response's query_id matches the actual published event_id."""

    def test_response_query_id_matches_fixed_uuid(self, client, monkeypatch):
        import uuid

        fixed_uuid = uuid.UUID("12345678-1234-5678-1234-567812345678")
        monkeypatch.setattr("guardian.query_api.service.uuid.uuid4", lambda: fixed_uuid)

        response = client.post(
            "/ingest",
            json={"query": "SELECT 1", "client_id": "test_client"},
        )

        data = response.json()
        assert data["query_id"] == f"event_{fixed_uuid}"

    def test_response_query_id_matches_published_event_id(self, client, monkeypatch):
        from guardian.query_api import service

        captured = {}
        original_publish = service.broker.publish_event

        def spy_publish_event(event_id, event_type, payload):
            captured["event_id"] = event_id
            return original_publish(event_id, event_type, payload)

        monkeypatch.setattr(service.broker, "publish_event", spy_publish_event)

        response = client.post(
            "/ingest",
            json={"query": "SELECT 1", "client_id": "test_client"},
        )
        data = response.json()

        assert captured.get("event_id") == data["query_id"]
