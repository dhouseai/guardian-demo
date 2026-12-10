# component: shared_mimo_hub
# role: active_consumer_memory_record_storage
# consumes: guardian/shared/wiki_writer.py, sqlite3
# produces: UserMemoryStore (a base of user_memory.UserMemoryEngine)
# db_role: sqlite_wal_and_posix_atomic_files

"""The memory pyramid's per-user paths and record storage (HERA-018), split
out of user_memory.py (D-1a): records/records.jsonl, written through
wiki_writer.atomic_write, and its records/state.db mirror in SQLite WAL mode.
A base class: it reads self._workspace_root, which UserMemoryEngine sets.
"""

import json
import sqlite3
from pathlib import Path

from guardian.shared.wiki_writer import atomic_write


class UserMemoryStore:
    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def _user_dir(self, tenant_id: str, user_id: str) -> Path:
        return (
            self._workspace_root / "memory" / "long_term" / "tenants" / tenant_id
            / "users" / user_id
        )

    def _records_jsonl_path(self, tenant_id: str, user_id: str) -> Path:
        return self._user_dir(tenant_id, user_id) / "records" / "records.jsonl"

    def _records_db_path(self, tenant_id: str, user_id: str) -> Path:
        return self._user_dir(tenant_id, user_id) / "records" / "state.db"

    def _topics_dir(self, tenant_id: str, user_id: str) -> Path:
        return self._user_dir(tenant_id, user_id) / "topics"

    def _profile_path(self, tenant_id: str, user_id: str) -> Path:
        return self._user_dir(tenant_id, user_id) / "profile.md"

    # ------------------------------------------------------------------
    # records.jsonl + records/state.db I/O
    # ------------------------------------------------------------------

    def _load_records(self, tenant_id: str, user_id: str) -> list:
        path = self._records_jsonl_path(tenant_id, user_id)
        if not path.exists():
            return []
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records

    def _save_records(self, tenant_id: str, user_id: str, records: list) -> None:
        path = self._records_jsonl_path(tenant_id, user_id)
        content = "\n".join(json.dumps(r) for r in records)
        content = content + "\n" if content else ""
        atomic_write(path, content)

    @staticmethod
    def _init_records_db(db_path: Path) -> sqlite3.Connection:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_records (
                record_id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                content TEXT NOT NULL,
                source_message_ids TEXT NOT NULL,
                priority_score INTEGER NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                reconciliation_state TEXT NOT NULL,
                metadata_json TEXT
            )
            """
        )
        conn.commit()
        return conn

    def _persist_records_to_db(self, tenant_id: str, user_id: str, records: list) -> None:
        conn = self._init_records_db(self._records_db_path(tenant_id, user_id))
        try:
            conn.executemany(
                """
                INSERT OR REPLACE INTO memory_records
                    (record_id, type, content, source_message_ids, priority_score,
                     created_at_ms, updated_at_ms, reconciliation_state, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["record_id"],
                        r["type"],
                        r["content"],
                        json.dumps(r["source_message_ids"]),
                        r["priority_score"],
                        r["created_at_ms"],
                        r["updated_at_ms"],
                        r["reconciliation_state"],
                        r.get("metadata_json", ""),
                    )
                    for r in records
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def _delete_all_record_rows(self, tenant_id: str, user_id: str) -> None:
        db_path = self._records_db_path(tenant_id, user_id)
        if not db_path.exists():
            return
        conn = self._init_records_db(db_path)
        try:
            conn.execute("DELETE FROM memory_records")
            conn.commit()
        finally:
            conn.close()
