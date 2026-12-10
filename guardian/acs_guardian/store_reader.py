# component: acs_guardian
# role: acs_guardian_chain_store_read_only_open
# consumes: guardian/acs_guardian/store.py, guardian/acs_guardian/store_layout.py,
#           guardian/shared/acs/keyring.py
# produces: StoreReader
# db_role: sqlite_read_only

"""A chain store opened to read only (note 7, D-3c). `agbom` and
`verify-chain` use it, so a mistyped `--store` is refused instead of
becoming a new, empty store.

**What it refuses, creating nothing:** a relative path; a store inside a
forbidden directory (as ChainStore); a folder that doesn't exist; a missing,
unreadable or unknown `store-layout` file (store_layout.py); a tenant id the
store's pattern or the fixed check refuses (store.py); a tenant with no file
in the store. Each tenant file is opened with SQLite's read-only URI
(`mode=ro`), so no write reaches it, and each read is one transaction.

**What SQLite itself writes.** A WAL database read with `mode=ro` needs its
`-shm` index. If the Guardian closed cleanly, so its `-wal` and `-shm` files
are gone, SQLite creates both beside the tenant file and, on Windows and
Linux, leaves them there empty (measured on 2026-11-23 with SQLite 3.42 and
3.45; Pyodide's 3.39 removed them). The next Guardian opens them as usual.
On POSIX they belong to whoever ran the command, so run it as the
Guardian's user. A read-only folder refuses the open. `immutable=1` would
avoid both, but it ignores the WAL: it misses what a live Guardian has
appended and not yet checkpointed (measured the same day)."""

import re
import sqlite3
from pathlib import Path
from typing import Callable, Optional

from guardian.acs_guardian.store import (
    TENANT_ID,
    StoreError,
    checked_pattern,
    read_entries,
    read_session,
    tenant_accepted,
)
from guardian.acs_guardian.store_layout import existing_layout_problem, tenant_file_name
from guardian.shared.acs.keyring import FORBIDDEN_DIRS, inside_forbidden


class StoreReader:
    def __init__(self, root, *, forbidden_dirs: tuple = FORBIDDEN_DIRS,
                 tenant_id_pattern: re.Pattern = TENANT_ID):
        self._tenant_id_pattern = checked_pattern(tenant_id_pattern)
        directory = Path(root)
        if not directory.is_absolute():
            raise StoreError("the store directory must be absolute")
        directory = directory.resolve()
        if inside_forbidden(directory, forbidden_dirs):
            raise StoreError("the store must live outside the repository")
        if not directory.is_dir():
            raise StoreError("there is no store folder at that path")
        problem = existing_layout_problem(directory)
        if problem:
            raise StoreError(problem)
        self._root = directory
        self._connections: dict[str, sqlite3.Connection] = {}

    @property
    def root(self) -> Path:
        return self._root

    def accepts_tenant(self, tenant_id) -> bool:
        return tenant_accepted(self._tenant_id_pattern, tenant_id)

    def _connection(self, tenant_id: str) -> sqlite3.Connection:
        if not self.accepts_tenant(tenant_id):
            raise StoreError("invalid tenant id")
        found = self._connections.get(tenant_id)
        if found is None:
            path = self._root / tenant_file_name(tenant_id)
            if not path.is_file():
                raise StoreError("the store has no file for that tenant")
            try:
                found = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True,
                                        isolation_level=None)
            except sqlite3.Error as exc:
                raise StoreError(f"cannot open the tenant store: {type(exc).__name__}") from None
            self._connections[tenant_id] = found
        return found

    def _read(self, tenant_id: str, work: Callable[[sqlite3.Connection], object]):
        connection = self._connection(tenant_id)
        try:
            connection.execute("BEGIN")
            result = work(connection)
            connection.execute("COMMIT")
            return result
        except (sqlite3.Error, ValueError) as exc:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise StoreError(f"store read failed: {type(exc).__name__}") from None

    def session(self, tenant_id: str, session_id: str) -> Optional[dict]:
        return self._read(tenant_id, lambda c: read_session(c, session_id))

    def entries(self, tenant_id: str, session_id: str) -> list:
        return self._read(tenant_id, lambda c: read_entries(c, session_id))

    def close(self) -> None:
        for connection in self._connections.values():
            connection.close()
        self._connections.clear()
