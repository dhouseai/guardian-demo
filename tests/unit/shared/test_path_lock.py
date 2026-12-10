# component: m24_test_suite
# role: path_lock_registry_verification
# consumes: guardian/shared/path_lock.py, guardian/shared/query_pipeline.py,
#           guardian/shared/state_lock.py,
#           guardian/shared/atdp_logger.py
# produces: pytest_m24_sub8_8c_results
# db_role: none

"""HERA-024-SUB-8 part 8C: every per-file lock registry must give one lock per
file, however Path.resolve() happens to spell the path. On Windows it
sometimes returns the extended-length form (\\\\?\\C:\\...) while the file's
folder is being created, which split /query/stream's session lock in two."""

import os
import threading
from pathlib import Path

import pytest

from guardian.shared import query_pipeline, state_lock
from guardian.shared.atdp_logger import ATDPTrajectoryLogger
from guardian.shared.path_lock import path_lock_key


@pytest.fixture
def flapping_resolve(monkeypatch):
    """Path.resolve alternates between the plain and the extended-length form."""
    real_resolve = Path.resolve
    calls = {"n": 0}

    def resolve(self, strict=False):
        calls["n"] += 1
        plain = real_resolve(self, strict=strict)
        return Path("\\\\?\\" + str(plain)) if calls["n"] % 2 == 0 else plain

    monkeypatch.setattr(Path, "resolve", resolve)
    return calls


def test_the_key_needs_no_filesystem_and_folds_spellings(tmp_path):
    missing = tmp_path / "not" / "created" / "yet.json"
    assert path_lock_key(missing) == path_lock_key(str(missing))
    assert path_lock_key(tmp_path / "a" / ".." / "b.json") == path_lock_key(tmp_path / "b.json")
    assert os.path.isabs(path_lock_key("relative.json"))
    assert not missing.parent.exists()


@pytest.mark.skipif(os.name != "nt", reason="case folding is Windows behaviour")
def test_the_key_folds_case_on_windows(tmp_path):
    assert path_lock_key(tmp_path / "Session.JSON") == path_lock_key(tmp_path / "session.json")


def test_session_lock_is_one_lock_per_file(tmp_path, flapping_resolve):
    first = query_pipeline._get_session_lock("tenant-a", "session-1", tmp_path / "missing")
    second = query_pipeline._get_session_lock("tenant-a", "session-1", tmp_path / "missing")
    assert first is second


def test_state_lock_is_one_lock_per_folder(tmp_path, flapping_resolve):
    folder = tmp_path / "harness" / "state"
    assert state_lock.get_state_lock(folder) is state_lock.get_state_lock(folder)


def test_twenty_concurrent_first_writes_into_a_missing_folder_all_survive(tmp_path):
    storage = tmp_path / "atdp_trajectories"  # doesn't exist yet, as in the e2e test
    start = threading.Barrier(20)
    errors = []

    def write(n: int) -> None:
        try:
            start.wait()
            with query_pipeline._get_session_lock("tenant-a", "session-1", storage):
                logger = ATDPTrajectoryLogger("session-1", "tenant-a", storage_dir=storage)
                logger.log_step(f"obs {n}", {}, {"tool": "t"}, {}, 0.0, {})
        except Exception as exc:  # reported below
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(n,)) for n in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    final = ATDPTrajectoryLogger("session-1", "tenant-a", storage_dir=storage)
    assert final.step_count == 20
