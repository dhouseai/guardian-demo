# component: shared_mimo_hub
# role: anonymous_storage_quota
# consumes: guardian/shared/anonymous_session.py, guardian/shared/atdp_logger.py,
#           guardian/shared/anonymous_turn_bound.py, guardian/shared/session_owner.py
# produces: GLOBAL_CAP_BYTES, RETRY_AFTER_S, AnonymousStorageFull, AnonymousSessionExpired,
#           AnonymousStorage, storage_for, open_anonymous_turn, admit_anonymous_turn,
#           turn_bound (re-exported)
# db_role: posix_atomic_file_backed

"""Q17-P (P4-SEC F10b R2-2): the strict global quota on anonymous storage.

Every anonymous turn writes two files (session_owner): its session file
anonymous~{id}.json, rewritten whole by ATDPTrajectoryLogger, and its
data-proxy records trajectory_{id}.jsonl, appended by AnonymousDataProxy.
Together, under one storage_dir, they may hold at most GLOBAL_CAP_BYTES.

The cap is strict. An anonymous turn reserves turn_bound bytes, plus its
session file's current size, before its commit point (admit_anonymous_turn,
under the session lock), and the reservation succeeds only if bytes on disk
+ every live reservation + this one fit the cap, checked under one lock, so
concurrent turns can't jointly pass it. turn_bound is an upper bound on what
the turn adds (anonymous_turn_bound): its step serialised as the logger
serialises it, the extra indentation and CR of its place in the file, and its
record's redacted texts as the proxy writes them. The logger rewrites the
session file whole through a tmp copy, which holds a second copy of the file
until it replaces it: the session file's size covers that copy (review).
Once the turn has written (or failed), the reservation becomes the bytes it
actually added (measured with stat). A refused reservation raises
AnonymousStorageFull (query_api: 503, Retry-After RETRY_AFTER_S) before the
commit point and before any write, so a refused turn writes nothing, and
the Guardian never sees it end as completed. open_anonymous_turn refuses a
turn as early as possible, before the Guardian is asked anything, when no
byte is left. A session the sweep deleted while its turn waited for the
session lock is refused (AnonymousSessionExpired, a 400), so the turn can't
recreate it under its old ID; the same request sent again starts a new one.

Bytes on disk are counted on first use and recounted by every sweep
(anonymous_sweep, which also deletes what has expired). The recount's scan
doesn't hold the quota's lock, so turns aren't held up by it; bytes settled
while it ran are added to its total. A turn's bytes may so be counted twice
until the next sweep: the error only ever overcounts. Files are counted only
by their anonymous names: anonymous~* in the session directory (with a storage_dir override it
is shared with authenticated sessions, which are never counted or touched)
and every regular file in the records directory; symbolic links are
skipped. In-process, like the session lock: one query_api process."""

import logging
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Union

from guardian.shared.anonymous_session import require_issued_anonymous_id
from guardian.shared.anonymous_turn_bound import turn_bound
from guardian.shared.atdp_logger import session_file_path
from guardian.shared.atdp_paths import ANONYMOUS_PREFIX, ANONYMOUS_TENANT_ID, InvalidTrajectoryId
from guardian.shared.session_owner import anonymous_records_dir_for

logger = logging.getLogger(__name__)

GLOBAL_CAP_BYTES = 1 << 30
RETRY_AFTER_S = 600

_ID = r"[A-Za-z0-9_-]{1,64}"
SESSION_NAME = re.compile(rf"{re.escape(ANONYMOUS_PREFIX)}(?P<sid>{_ID})\.json")
SESSION_TMP_NAME = re.compile(rf"{re.escape(ANONYMOUS_PREFIX)}{_ID}\.json\.[0-9a-f]{{32}}\.tmp")
RECORDS_NAME = re.compile(rf"trajectory_(?P<sid>{_ID})\.jsonl")


class AnonymousStorageFull(Exception):
    """No room for this anonymous turn: HTTP 503, Retry-After RETRY_AFTER_S."""

    def __init__(self):
        super().__init__("anonymous storage full")


class AnonymousSessionExpired(InvalidTrajectoryId):
    """The sweep deleted this session while its turn waited: HTTP 400."""

    def __init__(self):
        super().__init__("this anonymous session has expired; send the request again")


class Entry(NamedTuple):
    """One counted file: kind is session, records, tmp or other."""

    kind: str
    session_id: Optional[str]
    path: Path
    size: int
    mtime: float


class AnonymousStorage:
    """The quota for one storage_dir (None: the canonical anonymous root)."""

    def __init__(self, storage_dir: Optional[Union[str, Path]] = None, cap: int = GLOBAL_CAP_BYTES):
        self.storage_dir = storage_dir
        self.sessions_dir, self.records_dir = _directories(storage_dir)
        self.cap = cap
        self._guard = threading.Lock()
        self._recounting = threading.Lock()  # one recount at a time
        self._settled_in_scan: Optional[int] = None  # while a recount scans
        self._expired: Dict[str, float] = {}  # session ID -> when the sweep deleted it
        self._reserved = 0
        self._used = sum(entry.size for entry in self.entries())

    @property
    def used(self) -> int:
        with self._guard:
            return self._used

    @property
    def reserved(self) -> int:
        with self._guard:
            return self._reserved

    def entries(self) -> List[Entry]:
        """Every counted file now: anonymous~ names in the session
        directory, every regular file in the records directory."""
        found = []
        for directory, records in ((self.sessions_dir, False), (self.records_dir, True)):
            try:
                with os.scandir(directory) as listing:
                    items = [item for item in listing if item.is_file(follow_symlinks=False)]
            except OSError:
                continue
            for item in items:
                kind, sid = _classify(item.name, records)
                if kind is None:
                    continue
                try:
                    status = item.stat(follow_symlinks=False)
                except OSError:
                    continue  # gone since the listing
                found.append(Entry(kind, sid, Path(item.path), status.st_size, status.st_mtime))
        return found

    def check_room(self) -> None:
        """AnonymousStorageFull if not one byte is left."""
        with self._guard:
            if self._used + self._reserved >= self.cap:
                raise AnonymousStorageFull()

    def reserve(self, nbytes: int) -> int:
        """Reserve nbytes, or AnonymousStorageFull if they don't fit."""
        with self._guard:
            if self._used + self._reserved + nbytes > self.cap:
                raise AnonymousStorageFull()
            self._reserved += nbytes
        return nbytes

    def settle(self, reserved: int, written: int) -> None:
        """A reservation becomes the bytes its turn actually added."""
        with self._guard:
            self._reserved -= reserved
            self._used += written
            if self._settled_in_scan is not None:
                self._settled_in_scan += max(written, 0)
        if written > reserved:  # turn_bound is an upper bound: this is a defect
            logger.warning(
                "anonymous turn wrote %d bytes over its %d-byte bound", written - reserved, reserved
            )

    def forget(self, nbytes: int) -> None:
        """nbytes were deleted."""
        with self._guard:
            self._used = max(0, self._used - nbytes)

    def recount(self) -> int:
        """Bytes on disk, counted afresh. The scan runs outside the lock;
        bytes settled meanwhile are added on top, as they may be missing from
        it (if not, they are counted twice: never under)."""
        with self._recounting:
            with self._guard:
                self._settled_in_scan = 0
            scanned = sum(entry.size for entry in self.entries())
            with self._guard:
                self._used = scanned + self._settled_in_scan
                self._settled_in_scan = None
                return self._used

    def expire(self, session_id: str, now: float) -> None:
        """The sweep deleted session_id's session file (holding its session lock)."""
        with self._guard:
            self._expired[session_id] = now

    def forget_expired(self, before: float) -> None:
        """Stop remembering sessions deleted before `before`."""
        with self._guard:
            self._expired = {sid: at for sid, at in self._expired.items() if at >= before}

    def require_unexpired(self, session_id: str) -> None:
        """AnonymousSessionExpired if the sweep deleted session_id."""
        with self._guard:
            if session_id in self._expired:
                raise AnonymousSessionExpired()


def _classify(name: str, records: bool):
    if records:
        match = RECORDS_NAME.fullmatch(name)
        if match:
            return "records", match["sid"]
        return ("tmp" if name.endswith(".tmp") else "other"), None
    match = SESSION_NAME.fullmatch(name)
    if match:
        return "session", match["sid"]
    if SESSION_TMP_NAME.fullmatch(name):
        return "tmp", None
    return None, None  # not an anonymous file: never counted or touched


_STORAGES: Dict[tuple, AnonymousStorage] = {}
_STORAGES_LOCK = threading.Lock()


def _directories(storage_dir) -> tuple:
    return (
        session_file_path(ANONYMOUS_TENANT_ID, "x", storage_dir, anonymous=True).parent,
        anonymous_records_dir_for(storage_dir),
    )


def storage_for(storage_dir: Optional[Union[str, Path]] = None) -> AnonymousStorage:
    """The process's one AnonymousStorage for storage_dir's two directories
    (resolved now: the default root is read at each call, as the writers do)."""
    key = tuple(str(Path(path).resolve()) for path in _directories(storage_dir))
    with _STORAGES_LOCK:
        found = _STORAGES.get(key)
        if found is None:
            found = _STORAGES[key] = AnonymousStorage(storage_dir)
        return found


def open_anonymous_turn(session_id, storage_dir: Optional[Union[str, Path]] = None) -> None:
    """An anonymous turn's first check, before anything runs: its ID must be
    one HERA issued (UnissuedAnonymousSessionId, a 400) and storage must
    have room left (AnonymousStorageFull, a 503)."""
    require_issued_anonymous_id(session_id)
    storage = storage_for(storage_dir)
    storage.require_unexpired(session_id)
    storage.check_room()


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


@contextmanager
def admit_anonymous_turn(
    authenticated: bool, storage_dir, session_id: str, results: list, guard
) -> Iterator[None]:
    """Around an anonymous turn's commit point and writes (the caller holds
    the session lock): AnonymousSessionExpired on entry if the sweep deleted
    the session, AnonymousStorageFull if turn_bound and the session file's
    tmp copy don't fit; on exit the reservation settles to the bytes written.
    Nothing for an authenticated turn."""
    if authenticated:
        yield
        return
    storage = storage_for(storage_dir)
    storage.require_unexpired(session_id)
    files = (
        session_file_path(ANONYMOUS_TENANT_ID, session_id, storage_dir, anonymous=True),
        storage.records_dir / f"trajectory_{session_id}.jsonl",
    )
    before = sum(_size(path) for path in files)
    bound = turn_bound(session_id, results, guard.query, guard.memory_context)
    reserved = storage.reserve(bound + _size(files[0]))  # + the logger's tmp copy
    try:
        yield
    finally:
        storage.settle(reserved, sum(_size(path) for path in files) - before)
