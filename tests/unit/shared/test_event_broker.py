"""Unit tests for SQLiteWALBroker."""

import threading
from pathlib import Path

import pytest

from guardian.shared.event_broker import SQLiteWALBroker


def test_default_path_resolution_targets_repo_root():
    """Default path resolution must anchor to the real project root,
    computed independently of event_broker.py's own path arithmetic
    (this test lives at tests/unit/shared/test_event_broker.py, which
    is 3 directories below the project root, so parents[3] from HERE
    reaches the same root a different way)."""
    repo_root = Path(__file__).resolve().parents[3]
    expected_db_path = repo_root / "memory" / "long_term" / "events.db"
    expected_wal = expected_db_path.with_name(expected_db_path.name + "-wal")
    expected_shm = expected_db_path.with_name(expected_db_path.name + "-shm")

    broker = SQLiteWALBroker()
    try:
        assert broker._db_path == expected_db_path
    finally:
        # Close the connection and force a WAL checkpoint so Windows releases
        # all file locks on the .db, .-wal, and .-shm files.
        try:
            conn = broker._get_connection()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.close()
        except Exception:
            pass
        import gc
        import time

        gc.collect()
        for path in (expected_db_path, expected_wal, expected_shm):
            if path.exists():
                for _attempt in range(5):
                    try:
                        path.unlink()
                        break
                    except PermissionError:
                        time.sleep(0.1)


def test_custom_db_path_is_honored(tmp_path):
    """Custom db_path must be used verbatim and the DB file must exist on disk."""
    custom = tmp_path / "custom_events.db"
    broker = SQLiteWALBroker(db_path=custom)
    assert broker._db_path == custom
    assert custom.exists()


def test_broker_has_no_dead_lock_attribute(tmp_path):
    """_lock must not be set on the broker — it is dead code that never
    gets read or initialized anywhere in this class."""
    broker = SQLiteWALBroker(db_path=tmp_path / "events.db")
    assert not hasattr(broker, "_lock")


def test_transaction_closes_connection_on_exit(tmp_path):
    """The _transaction context manager must close the connection on exit."""
    broker = SQLiteWALBroker(db_path=tmp_path / "events.db")
    with broker._transaction() as conn:
        conn.execute(
            "INSERT INTO events_log (event_id, event_type, payload, timestamp, status) "
            "VALUES ('evt_x', 'T', NULL, '0', 'PENDING')"
        )
    import sqlite3

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_transaction_commits_on_successful_exit(tmp_path):
    """A successful _transaction must commit and close the connection."""
    broker = SQLiteWALBroker(db_path=tmp_path / "events.db")
    with broker._transaction() as conn:
        conn.execute(
            "INSERT INTO events_log (event_id, event_type, payload, timestamp, status) "
            "VALUES ('evt_y', 'T', NULL, '0', 'PENDING')"
        )
    # A fresh connection must see the committed row.
    check_conn = broker._get_connection()
    try:
        row = check_conn.execute(
            "SELECT event_id FROM events_log WHERE event_id = 'evt_y'"
        ).fetchone()
        assert row is not None
    finally:
        check_conn.close()


def test_publish_event_uses_no_dunder_import(tmp_path):
    """publish_event must not use __import__ for stdlib imports."""
    import inspect

    import guardian.shared.event_broker as event_broker_module

    source = inspect.getsource(event_broker_module)
    assert "__import__" not in source


def test_publish_event_duplicate_id_does_not_reset_processed_status(tmp_path):
    """A duplicate event_id must be a safe no-op when the row is already PROCESSED."""
    broker = SQLiteWALBroker(db_path=tmp_path / "events.db")
    broker.publish_event("evt_dup", "SOME_TYPE", b"payload_v1")

    consumed = broker.consume_pending_events("SOME_TYPE")
    assert len(consumed) == 1

    result = broker.publish_event("evt_dup", "SOME_TYPE", b"payload_v1")
    assert result is True
    assert broker.consume_pending_events("SOME_TYPE") == []


def test_events_log_has_status_event_type_index(tmp_path):
    """events_log must have an index on (status, event_type) for consume_pending_events."""
    broker = SQLiteWALBroker(db_path=tmp_path / "events.db")
    with broker._transaction() as conn:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_events_status_type'"
        ).fetchone()
    assert row is not None


def test_consume_pending_events_is_atomic_under_concurrent_consumers(tmp_path):
    """consume_pending_events must be atomic — no duplicates or lost events
    under concurrent access."""
    db_path = tmp_path / "events.db"
    setup_broker = SQLiteWALBroker(db_path=db_path)
    for i in range(20):
        setup_broker.publish_event(f"evt_{i}", "RACE_TYPE", b"payload")

    results = []
    results_lock = threading.Lock()

    def worker():
        broker = SQLiteWALBroker(db_path=db_path)
        events = broker.consume_pending_events("RACE_TYPE")
        with results_lock:
            results.extend(e["event_id"] for e in events)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 20
    assert len(set(results)) == 20
