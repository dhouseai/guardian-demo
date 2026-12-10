# component: acs_guardian
# role: acs_guardian_session_context_chain_store
# consumes: guardian/shared/acs/chain.py, guardian/shared/acs/canonical.py,
#           guardian/acs_guardian/store_layout.py
# produces: ChainStore, StoreError, TENANT_ID, safe_tenant_id, tenant_file_name,
#           checked_pattern, tenant_accepted, read_session, read_entries
# db_role: sqlite_wal_append_only

"""The Guardian's SessionContext chain store (P4-SEC F16-T04; C-31 to C-33;
AD-4 as the user settled it in the F16 brief: tenant-partitioned SQLite in
WAL mode, synced on every ACS round trip, a Guardian restart terminating
live sessions).

**Layout.** One SQLite file per tenant, named by `tenant_file_name`, under a
Guardian-owned directory outside the repository and every other forbidden
directory (R-1; F17 off the path; keyring.inside_forbidden). store_layout.py
has the names (hex, R-17), the `store-layout` file that refuses a store
from before them (R-21) and the Windows path-length check (R-24).
The tenant id must match the store's `tenant_id_pattern`, by default HERA's
own identifier form `TENANT_ID`, `[A-Za-z0-9_-]{1,64}` (U-4: ACS v0.1 has no
isolation rules; this is HERA's). Whatever the pattern, it must also pass
`safe_tenant_id`, a fixed check no setting widens: 1 to 64 UTF-8 bytes
(so a file name stays under 150 characters), no `/`, backslash, `:`, `..`,
NUL or other control character. Hex names no longer need the separator
rules; they stay because the id also goes into log lines, trace events,
CLI output and HERA's records, which must not read as a path or split
a line (R-25).
Tables: `sessions` (status, pinned key_id, head, entry count, the session's
canonical AgBOM) and `entries` (one ContextEntry per content-bearing step,
its canonical JSON, entry_hash and the decision). Triggers refuse UPDATE and
DELETE on `entries`: the chain is append-only in the store itself.

**Durability.** `journal_mode=WAL`, `synchronous=FULL`: each append commits,
and is synced, before its chain_hash goes back to the client. An append runs
in one `BEGIN IMMEDIATE` transaction: read the head, build the entry with
`previous_hash` = head (none for the first), compute entry_hash by §8.2
(T02 `compute_entry_hash`), insert, move the head, commit. Any failure rolls
back and raises StoreError, which the engine turns into -32603: never an
unchained ALLOW (FC12, Guardian side).

**Lifecycle.** A session row is `open` from its handshake until sessionEnd
seals it (`sealed`), it idles out (`expired`) or the Guardian restarts:
`terminate_open_sessions` marks every open row `terminated_restart` at
startup, since replay state lived in memory and v0.1 can't resume a session
(spec.md:77). A `tenant-*.sqlite3` that names no tenant this store accepts
stops startup, naming every such file, rather than leaving its sessions
open (R-18, R-25).
Status is metadata beside the chain; it never edits an entry.

**Reading only.** `agbom` and `verify-chain` read through store_reader.py's
StoreReader, which creates nothing (note 7, D-3c); the tenant checks and
the read queries below are shared with it."""

import json
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Callable, Optional

from guardian.acs_guardian.store_layout import (
    layout_problem,
    path_length_problem,
    tenant_file_name,
    tenant_of,
)
from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.chain import compute_entry_hash
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.keyring import FORBIDDEN_DIRS, inside_forbidden

TENANT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}", re.ASCII)
_UNSAFE = re.compile(r"[/\\:\x00-\x1f\x7f]")
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, key_id TEXT NOT NULL,"
    " status TEXT NOT NULL, opened_at TEXT NOT NULL, closed_at TEXT, head TEXT,"
    " entry_count INTEGER NOT NULL DEFAULT 0, agbom_json TEXT)",
    "CREATE TABLE IF NOT EXISTS entries (session_id TEXT NOT NULL, seq INTEGER NOT NULL,"
    " entry_json TEXT NOT NULL, entry_hash TEXT NOT NULL, decision TEXT NOT NULL,"
    " PRIMARY KEY (session_id, seq))",
    "CREATE TRIGGER IF NOT EXISTS entries_no_update BEFORE UPDATE ON entries"
    " BEGIN SELECT RAISE(ABORT, 'append-only'); END",
    "CREATE TRIGGER IF NOT EXISTS entries_no_delete BEFORE DELETE ON entries"
    " BEGIN SELECT RAISE(ABORT, 'append-only'); END",
)


class StoreError(Exception):
    """The chain store couldn't do what was asked; nothing was committed."""


def safe_tenant_id(tenant_id) -> bool:
    """Whether tenant_id passes the fixed check, whatever the store's pattern
    allows. The byte cap bounds the file name; the separator and control
    character rules keep the id safe where it is printed (module docstring)."""
    if type(tenant_id) is not str:
        return False
    try:
        size = len(tenant_id.encode("utf-8"))
    except UnicodeEncodeError:  # a lone surrogate names no file
        return False
    return 0 < size <= 64 and ".." not in tenant_id and _UNSAFE.search(tenant_id) is None


def checked_pattern(pattern) -> re.Pattern:
    if not isinstance(pattern, re.Pattern) or type(pattern.pattern) is not str:
        raise StoreError("the tenant id pattern must be a compiled str pattern")
    return pattern


def tenant_accepted(pattern: re.Pattern, tenant_id) -> bool:
    return safe_tenant_id(tenant_id) and pattern.fullmatch(tenant_id) is not None


def read_session(connection: sqlite3.Connection, session_id: str) -> Optional[dict]:
    row = connection.execute("SELECT key_id, status, opened_at, closed_at, head, entry_count,"
                             " agbom_json FROM sessions WHERE session_id = ?",
                             (session_id,)).fetchone()
    if row is None:
        return None
    names = ("key_id", "status", "opened_at", "closed_at", "head", "entry_count")
    found = dict(zip(names, row[:6], strict=True))
    found["agbom"] = json.loads(row[6]) if row[6] else None
    return found


def read_entries(connection: sqlite3.Connection, session_id: str) -> list:
    rows = connection.execute("SELECT entry_json FROM entries WHERE session_id = ? ORDER BY seq",
                              (session_id,)).fetchall()
    return [json.loads(row[0]) for row in rows]


class ChainStore:
    def __init__(self, root, *, forbidden_dirs: tuple = FORBIDDEN_DIRS,
                 tenant_id_pattern: re.Pattern = TENANT_ID):
        self._tenant_id_pattern = checked_pattern(tenant_id_pattern)
        directory = Path(root)
        if not directory.is_absolute():
            raise StoreError("the store directory must be absolute")
        directory = directory.resolve()
        if inside_forbidden(directory, forbidden_dirs):
            raise StoreError("the store must live outside the repository")
        problem = path_length_problem(directory)  # R-24
        if problem:
            raise StoreError(problem)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        problem = layout_problem(directory)  # R-21
        if problem:
            raise StoreError(problem)
        self._root = directory
        self._lock = threading.Lock()
        self._connections: dict[str, tuple[sqlite3.Connection, threading.Lock]] = {}

    @property
    def root(self) -> Path:
        return self._root

    def accepts_tenant(self, tenant_id) -> bool:
        return tenant_accepted(self._tenant_id_pattern, tenant_id)

    def _tenant(self, tenant_id: str) -> tuple[sqlite3.Connection, threading.Lock]:
        if not self.accepts_tenant(tenant_id):
            raise StoreError("invalid tenant id")
        with self._lock:
            found = self._connections.get(tenant_id)
            if found is None:
                found = (self._open(self._root / tenant_file_name(tenant_id)), threading.Lock())
                self._connections[tenant_id] = found
            return found

    @staticmethod
    def _open(path: Path) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False,
                                         timeout=5.0)
            if connection.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() != "wal":
                raise StoreError("WAL mode unavailable")
            connection.execute("PRAGMA synchronous=FULL")
            for statement in _SCHEMA:
                connection.execute(statement)
        except sqlite3.Error as exc:
            raise StoreError(f"cannot open the tenant store: {type(exc).__name__}") from None
        if os.name == "posix":
            os.chmod(path, 0o600)
        return connection

    def _run(self, tenant_id: str, work: Callable[[sqlite3.Connection], object]):
        connection, lock = self._tenant(tenant_id)
        with lock:
            try:
                connection.execute("BEGIN IMMEDIATE")
                result = work(connection)
                connection.execute("COMMIT")
                return result
            except BaseException as exc:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if isinstance(exc, (StoreError, KeyboardInterrupt, SystemExit)):
                    raise
                raise StoreError(f"store transaction failed: {type(exc).__name__}") from None

    def open_session(self, tenant_id: str, session_id: str, key_id: str, opened_at: str) -> None:
        def work(connection):
            connection.execute("INSERT INTO sessions (session_id, key_id, status, opened_at)"
                               " VALUES (?, ?, 'open', ?)", (session_id, key_id, opened_at))
        self._run(tenant_id, work)

    def append(self, tenant_id: str, session_id: str, build: Callable[[Optional[str], int], dict],
               decision: str, *, agbom: Optional[dict] = None) -> tuple[dict, str]:
        """Append the entry `build(head, seq)` returns; return it with its
        entry_hash set, and the new head. `agbom` (an allowed AgBOM step's
        document) becomes the session's AgBOM in the same transaction (R2-5)."""
        def work(connection):
            row = connection.execute("SELECT status, head, entry_count FROM sessions"
                                     " WHERE session_id = ?", (session_id,)).fetchone()
            if row is None or row[0] != "open":
                raise StoreError("the session is not open")
            head, seq = row[1], row[2]
            entry = build(head, seq)
            try:
                entry["entry_hash"] = compute_entry_hash(entry, first_in_session=head is None)
                text = canonicalize(entry).decode("utf-8")
                agbom_text = None if agbom is None else canonicalize(agbom).decode("utf-8")
            except AcsError as exc:
                raise StoreError(f"entry hashing failed: {exc.reason}") from None
            connection.execute("INSERT INTO entries (session_id, seq, entry_json, entry_hash,"
                               " decision) VALUES (?, ?, ?, ?, ?)",
                               (session_id, seq, text, entry["entry_hash"], decision))
            connection.execute("UPDATE sessions SET head = ?, entry_count = ? WHERE"
                               " session_id = ?", (entry["entry_hash"], seq + 1, session_id))
            if agbom_text is not None:
                connection.execute("UPDATE sessions SET agbom_json = ? WHERE session_id = ?",
                                   (agbom_text, session_id))
            return entry, entry["entry_hash"]
        return self._run(tenant_id, work)

    def close_session(self, tenant_id: str, session_id: str, status: str, closed_at: str) -> None:
        self._run(tenant_id, lambda c: c.execute(
            "UPDATE sessions SET status = ?, closed_at = ? WHERE session_id = ? AND"
            " status = 'open'", (status, closed_at, session_id)))

    def terminate_open_sessions(self, closed_at: str) -> int:
        """At Guardian startup: every open session in every tenant ends.
        StoreError, naming them all, for files that name no accepted tenant."""
        tenants = {path.name: tenant_of(path.name)
                   for path in sorted(self._root.glob("tenant-*.sqlite3"))}
        unnamed = [name for name, tenant in tenants.items() if tenant is None]
        unsafe = [name for name, tenant in tenants.items()
                  if tenant is not None and not safe_tenant_id(tenant)]
        refused = [name for name, tenant in tenants.items()
                   if tenant is not None and safe_tenant_id(tenant)
                   and not self.accepts_tenant(tenant)]
        reasons = []
        if unnamed:
            reasons.append(f"not a store file name: {', '.join(unnamed)}")
        if unsafe:
            reasons.append(f"a tenant id the fixed check refuses: {', '.join(unsafe)}")
        if refused:
            reasons.append(f"a tenant --tenant-id-pattern refuses: {', '.join(refused)}")
        if reasons:
            raise StoreError("the store has files this Guardian won't open ("
                             + "; ".join(reasons) + "); move them out of the store")
        count = 0
        for tenant_id in tenants.values():
            count += self._run(tenant_id, lambda c: c.execute(
                "UPDATE sessions SET status = 'terminated_restart', closed_at = ? WHERE"
                " status = 'open'", (closed_at,)).rowcount)
        return count

    def session(self, tenant_id: str, session_id: str) -> Optional[dict]:
        return self._run(tenant_id, lambda c: read_session(c, session_id))

    def entries(self, tenant_id: str, session_id: str) -> list:
        return self._run(tenant_id, lambda c: read_entries(c, session_id))

    def close(self) -> None:
        with self._lock:
            for connection, _ in self._connections.values():
                connection.close()
            self._connections.clear()
