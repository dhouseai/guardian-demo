# component: shared_mimo_hub
# role: sqlite_event_log_broker
# consumes: guardian/shared/event_pb2.py
# produces: SQLiteWALBroker
# db_role: concurrent_sqlite_wal_read_write

import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class SQLiteWALBroker:
    """High-performance local SQLite Write-Ahead Logging (WAL) Event Broker.

    Enables concurrent, non-blocking multi-agent reads and writes by using
    WAL journal mode for better concurrency performance.
    """

    def __init__(self, db_path: Optional[Union[str, Path]] = None):
        """Initialize the broker. If db_path is given, use it verbatim.
        Otherwise, dynamically resolve the default path relative to the
        project root (unchanged legacy behavior)."""
        if db_path is not None:
            self._db_path = Path(db_path)
        else:
            # Dynamically resolve DB_PATH relative to project root.
            # event_broker.py is 2 directories below the project root
            # (guardian/shared/event_broker.py), matching the same
            # parents[2] convention guardian/query_api/service.py already uses
            # for its own BASE_DIR.
            BASE_DIR = Path(__file__).resolve().parents[2]
            self._db_path = BASE_DIR / "memory" / "long_term" / "events.db"

        # Ensure parent directory exists
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize the events_log table with WAL mode
        self._init_table()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a new SQLite connection with WAL mode enabled."""
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @contextmanager
    def _transaction(self):
        """Context manager that yields a connection inside a transaction.
        Commits on successful exit, rolls back on exception, and closes the
        connection either way."""
        conn = self._get_connection()
        try:
            conn.execute("BEGIN")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_table(self):
        """Initialize the events_log table if it doesn't exist."""
        try:
            with self._transaction() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS events_log (
                        event_id TEXT PRIMARY KEY,
                        event_type TEXT NOT NULL,
                        payload BLOB,
                        timestamp TEXT NOT NULL,
                        status TEXT DEFAULT 'PENDING'
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_status_type "
                    "ON events_log(status, event_type)"
                )
                logger.info("Events log table initialized at %s", self._db_path)
        except sqlite3.Error as e:
            logger.error("Failed to initialize events_log table: %s", e)

    def publish_event(self, event_id: str, event_type: str, payload: bytes) -> bool:
        """Write an event to the database and commit the transaction.

        Args:
            event_id: Unique identifier for the event
            event_type: Type of the event
            payload: Serialized Protobuf bytes

        Returns:
            True if the event was successfully written (including when a
            duplicate event_id is silently ignored as already-published),
            False otherwise
        """
        try:
            with self._transaction() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO events_log "
                    "(event_id, event_type, payload, timestamp, status) "
                    "VALUES (?, ?, ?, ?, 'PENDING')",
                    (event_id, event_type, payload, str(time.time())),
                )
            logger.debug("Published event %s of type %s", event_id, event_type)
            return True
        except sqlite3.Error as e:
            logger.error("Failed to publish event %s: %s", event_id, e)
            return False

    def consume_pending_events(self, event_type: str) -> List[Dict]:
        """Atomically claim and fetch all PENDING events of the given
        type in a single statement, so no event can be claimed twice or
        slip through unclaimed under concurrent consumers.

        Args:
            event_type: Type of events to consume

        Returns:
            List of dicts containing event_id, payload, and timestamp for
            each consumed event
        """
        try:
            with self._transaction() as conn:
                cursor = conn.execute(
                    """
                    UPDATE events_log
                    SET status = 'PROCESSED'
                    WHERE status = 'PENDING' AND event_type = ?
                    RETURNING event_id, payload, timestamp
                    """,
                    (event_type,),
                )
                rows = cursor.fetchall()

            if not rows:
                logger.debug("No pending events found for type %s", event_type)
                return []

            results = [{"event_id": row[0], "payload": row[1], "timestamp": row[2]} for row in rows]

            logger.info("Consumed %d pending events of type %s", len(results), event_type)
            return results

        except sqlite3.Error as e:
            logger.error("Failed to consume pending events for type %s: %s", event_type, e)
            return []
