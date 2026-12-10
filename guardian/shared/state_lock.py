# component: shared_mimo_hub
# role: per_folder_state_lock
# consumes: guardian/shared/path_lock.py
# produces: TenantStateLock, get_state_lock, STATE_LOCK_TIMEOUT_SECONDS
# db_role: none

"""A folder's state lock, shared by everything in the process: an OS file
lock on {folder}/.lock, re-entrant per thread. FitRegistry takes it around
each write to its machine folder."""

import os
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Union

from guardian.shared.path_lock import path_lock_key

if os.name == "nt":
    import msvcrt
else:
    import fcntl

STATE_LOCK_TIMEOUT_SECONDS = 60.0


class TenantStateLock:
    """Serialises one tenant's state mutations across threads and processes.

    An in-process RLock plus an exclusive OS lock on state/.lock (fcntl.flock
    on POSIX, msvcrt.locking on Windows). Re-entrant for the owning thread:
    the OS lock is taken on the outermost acquire and released on the
    outermost release. Waiting for another process gives up with
    TimeoutError after `timeout` seconds."""

    def __init__(self, state_dir: Path, timeout: float = STATE_LOCK_TIMEOUT_SECONDS):
        self._path = Path(state_dir) / ".lock"
        self._timeout = timeout
        self._thread_lock = threading.RLock()
        self._depth = 0
        self._fd: Optional[int] = None

    def _lock_file(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._path), os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise TimeoutError(f"timed out waiting for {self._path}") from None
                time.sleep(0.05)
        self._fd = fd

    def _unlock_file(self) -> None:
        fd, self._fd = self._fd, None
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> "TenantStateLock":
        self._thread_lock.acquire()
        try:
            if self._depth == 0:
                self._lock_file()
        except BaseException:
            self._thread_lock.release()
            raise
        self._depth += 1
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._depth -= 1
        try:
            if self._depth == 0:
                self._unlock_file()
        finally:
            self._thread_lock.release()


# One TenantStateLock per directory, shared by everything in the process.
# The OS file lock underneath isn't re-entrant across separate lock objects,
# so two independently created locks on one directory would deadlock a
# thread that nests them.
_STATE_LOCKS: Dict[str, TenantStateLock] = {}
_STATE_LOCKS_GUARD = threading.Lock()


def get_state_lock(lock_dir: Union[str, Path]) -> TenantStateLock:
    """The process-wide TenantStateLock for lock_dir (its .lock file lives
    there). Used by FitRegistry for its machine folder."""
    key = path_lock_key(lock_dir)  # not resolve(): see path_lock (HERA-024-SUB-8 8C)
    with _STATE_LOCKS_GUARD:
        if key not in _STATE_LOCKS:
            _STATE_LOCKS[key] = TenantStateLock(Path(os.path.abspath(lock_dir)))
        return _STATE_LOCKS[key]
