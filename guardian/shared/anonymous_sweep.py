# component: shared_mimo_hub
# role: anonymous_storage_retention
# consumes: guardian/shared/anonymous_storage.py, guardian/shared/query_session.py
# produces: RETENTION_S, TMP_RETENTION_S, SWEEP_INTERVAL_S, EXPIRED_ID_MEMORY_S, SweepReport, sweep,
#           AnonymousSweeper, start_anonymous_sweeper, stop_anonymous_sweeper
# db_role: posix_atomic_file_backed

"""Q17-P (P4-SEC F10b R2-2): retention for anonymous storage.

An anonymous session's files (anonymous_storage: its session file and its
records file) are hard-deleted together once the newer of the two was last
written more than RETENTION_S ago, so are a records file left without its
session file (an orphan) and its session file left without records. A
deleted session can't be continued: its ID gets a new one
(anonymous_session). Each deletion holds that session's lock
(query_session.get_session_lock, the one every writer of the session holds)
and re-reads both files' last-write times first, so a turn that wrote after
the sweep listed the session keeps it. Once its session file is gone, the ID
is remembered for EXPIRED_ID_MEMORY_S, so a turn that resolved it before the
deletion and took the lock after it is refused rather than recreating it
(anonymous_storage's AnonymousSessionExpired). A session file that couldn't
be deleted leaves the ID unmarked: it is still continued. Temporary files left by an
interrupted write go once older than TMP_RETENTION_S. Nothing else is
deleted: no file outside the two anonymous directories, no file without an
anonymous name, no symbolic link, no directory. A file that can't be
deleted now (Windows: still open) is left for the next sweep. Every sweep
ends with a recount of the quota (anonymous_storage).

query_api runs one sweep at startup, then one every SWEEP_INTERVAL_S on a
background thread until shutdown (start_anonymous_sweeper and
stop_anonymous_sweeper, query_api's lifecycle hooks). SWEEP_STORAGE_DIR is
the storage it sweeps: None, the canonical anonymous root, in production."""

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

from guardian.shared.anonymous_storage import AnonymousStorage, storage_for
from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID, InvalidTrajectoryId, session_file_path
from guardian.shared.query_session import get_session_lock

logger = logging.getLogger(__name__)

RETENTION_S = 24 * 3600
TMP_RETENTION_S = 3600
SWEEP_INTERVAL_S = 300
# Far longer than any turn waits between resolving its session and its lock.
EXPIRED_ID_MEMORY_S = 3600
SWEEP_STORAGE_DIR: Optional[Union[str, Path]] = None


@dataclass
class SweepReport:
    sessions_deleted: int = 0
    files_deleted: int = 0
    bytes_deleted: int = 0
    kept_busy: int = 0  # due for deletion, but couldn't be deleted now
    used_after: int = 0


def sweep(storage: AnonymousStorage, now: Optional[float] = None) -> SweepReport:
    """Delete what has expired in storage at now (time.time() by default)."""
    now = time.time() if now is None else now
    report = SweepReport()
    by_session: Dict[str, List] = {}
    for entry in storage.entries():
        if entry.kind in ("session", "records"):
            by_session.setdefault(entry.session_id, []).append(entry)
        elif entry.kind == "tmp" and now - entry.mtime > TMP_RETENTION_S:
            _delete(storage, [entry.path], report)
    for session_id, entries in by_session.items():
        if now - max(entry.mtime for entry in entries) > RETENTION_S:
            _expire(storage, session_id, [entry.path for entry in entries], now, report)
    storage.forget_expired(now - EXPIRED_ID_MEMORY_S)
    report.used_after = storage.recount()
    return report


def _expire(storage, session_id, paths, now, report) -> None:
    try:
        lock = get_session_lock(ANONYMOUS_TENANT_ID, session_id, storage.storage_dir, True)
    except InvalidTrajectoryId:
        return  # a name HERA never writes (a reserved device name): left alone
    with lock:
        current = [(path, _mtime(path)) for path in paths]
        current = [(path, mtime) for path, mtime in current if mtime is not None]
        if not current or now - max(mtime for _, mtime in current) <= RETENTION_S:
            return  # written since it was listed: kept
        gone = _delete(storage, [path for path, _ in current], report)
        # Still under the lock, so a turn waiting for it can't recreate the
        # file first. A session file that couldn't be deleted isn't marked: it
        # is still continued, rather than refused until a later sweep (review).
        if not session_file_path(
            ANONYMOUS_TENANT_ID, session_id, storage.storage_dir, anonymous=True
        ).exists():
            storage.expire(session_id, now)
        if gone:
            report.sessions_deleted += 1


def _mtime(path: Path) -> Optional[float]:
    try:
        status = path.lstat()
    except OSError:
        return None
    return status.st_mtime if path.is_file() and not path.is_symlink() else None


def _delete(storage, paths, report) -> bool:
    """Unlink each of paths; True if every one is gone."""
    gone = True
    for path in paths:
        try:
            size = path.lstat().st_size
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:
            gone = False
            report.kept_busy += 1
            logger.warning("anonymous sweep could not delete %s: %r", path.name, exc)
            continue
        storage.forget(size)
        report.files_deleted += 1
        report.bytes_deleted += size
    return gone


class AnonymousSweeper:
    """One sweep now, then one every interval_s on a daemon thread."""

    def __init__(
        self,
        storage: AnonymousStorage,
        interval_s: float = SWEEP_INTERVAL_S,
        clock: Callable[[], float] = time.time,
    ):
        self.storage, self.interval_s, self.clock = storage, interval_s, clock
        self.sweeps = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def run_once(self) -> Optional[SweepReport]:
        try:
            report = sweep(self.storage, self.clock())
        except Exception:  # a failed sweep must not end the service or the loop
            logger.exception("anonymous storage sweep failed")
            return None
        finally:
            self.sweeps += 1
        if report.files_deleted or report.kept_busy:
            logger.info("anonymous sweep: %s", report)
        return report

    def start(self) -> None:
        self.run_once()  # the startup sweep, before the service takes requests
        self._thread = threading.Thread(target=self._loop, name="anonymous-sweeper", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.run_once()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)


_ACTIVE: Optional[AnonymousSweeper] = None
_ACTIVE_LOCK = threading.Lock()


def start_anonymous_sweeper() -> AnonymousSweeper:
    """query_api's startup hook: the process's one sweeper, started once."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        if _ACTIVE is None:
            _ACTIVE = AnonymousSweeper(storage_for(SWEEP_STORAGE_DIR))
            _ACTIVE.start()
        return _ACTIVE


def stop_anonymous_sweeper() -> None:
    """query_api's shutdown hook."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        if _ACTIVE is not None:
            _ACTIVE.stop()
            _ACTIVE = None
