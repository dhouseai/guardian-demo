# component: p4_security_test_suite
# role: anonymous_storage_review_fixes_gate
# consumes: guardian/shared/anonymous_storage.py, guardian/shared/anonymous_sweep.py,
#           guardian/query_api/service.py, guardian/shared/query_pipeline.py
# produces: pytest_results
# db_role: none

"""Q17-P code review fixes (2026-10-22):

- the reservation covers the logger's tmp copy of the session file, so the
  strict cap holds while a turn rewrites it;
- a session the sweep deletes after its turn resolved it is refused (400),
  not recreated under its old ID; one whose session file couldn't be deleted
  is still continued (second review);
- the recount's scan doesn't hold the quota's lock, and bytes settled while
  it scans are not lost.

Synthetic data only; query_api in the production layout under tmp_path."""

import threading
import time
from pathlib import Path

import pytest

from guardian.query_api import service as query_service
from guardian.shared import query_pipeline
from guardian.shared.anonymous_storage import AnonymousSessionExpired, AnonymousStorage, storage_for
from guardian.shared.anonymous_sweep import EXPIRED_ID_MEMORY_S, RETENTION_S, sweep
from tests.unit.query_api import test_p4_sec_q17_anonymous_storage as q17

env = q17.env


def test_a_turn_without_room_for_its_session_files_tmp_copy_is_refused(env):
    sid = q17.started(env)
    storage = storage_for()
    storage.cap = storage.used + q17.bound_for(sid)  # the bound alone, not the tmp copy
    before = q17.snapshot(env.anonymous)

    response = q17.turn(env, session_id=sid)

    assert response.status_code == 503
    assert q17.snapshot(env.anonymous) == before and storage.reserved == 0


def _sweep_it_away(env, sid):
    now = time.time()
    for path in q17.paths(env, sid):
        q17.age(path, RETENTION_S + 1, now)
    assert sweep(storage_for(), now).sessions_deleted == 1


@pytest.mark.parametrize(
    "module, name",
    [
        (query_service, "stream_session"),  # after it resolved the ID as a continuation
        (query_pipeline, "open_anonymous_turn"),  # after the early check, before the lock
    ],
)
def test_a_session_swept_after_its_turn_resolved_it_is_refused_not_recreated(
    env, monkeypatch, module, name
):
    sid = q17.started(env)
    real = getattr(module, name)

    def then_sweep(*args, **kwargs):
        result = real(*args, **kwargs)
        _sweep_it_away(env, sid)
        return result

    monkeypatch.setattr(module, name, then_sweep)
    response = q17.turn(env, session_id=sid)

    assert response.status_code == 400 and "expired" in response.json()["detail"]
    assert not any(path.exists() for path in q17.paths(env, sid))
    assert storage_for().reserved == 0


def test_a_session_file_the_sweep_could_not_delete_is_still_continued(env, monkeypatch):
    """Second review: the ID was marked before the deletion, so a session file
    left on disk (Windows: still open) was refused with a 400 on every retry."""
    sid = q17.started(env)
    session, _records = q17.paths(env, sid)
    now = time.time()
    for path in q17.paths(env, sid):
        q17.age(path, RETENTION_S + 1, now)
    real_unlink = Path.unlink

    def busy_session_file(self, *args, **kwargs):
        if self.name == session.name:
            raise PermissionError("in use")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", busy_session_file)
    report = sweep(storage_for(), now)
    monkeypatch.setattr(Path, "unlink", real_unlink)

    assert report.kept_busy == 1 and session.exists()
    response = q17.turn(env, session_id=sid)
    assert response.status_code == 200
    assert response.headers[q17.ANONYMOUS_SESSION_HEADER] == sid


def test_the_same_request_sent_again_starts_a_new_session(env, monkeypatch):
    sid = q17.started(env)
    _sweep_it_away(env, sid)

    response = q17.turn(env, session_id=sid)

    assert response.status_code == 200
    assert response.headers[q17.ANONYMOUS_SESSION_HEADER] != sid


def test_an_expired_id_is_remembered_for_its_window_only(tmp_path):
    storage = AnonymousStorage(tmp_path)
    storage.expire("old", now=1_000.0)
    storage.expire("recent", now=1_000.0 + EXPIRED_ID_MEMORY_S)

    sweep(storage, now=1_001.0 + EXPIRED_ID_MEMORY_S)

    storage.require_unexpired("old")  # forgotten: no longer refused
    with pytest.raises(AnonymousSessionExpired):
        storage.require_unexpired("recent")


def test_reservations_are_not_held_up_by_a_recount_scan(tmp_path, monkeypatch):
    storage = AnonymousStorage(tmp_path)
    real_entries = storage.entries
    admitted = threading.Event()

    def reserve():
        storage.reserve(1)
        admitted.set()

    def slow_entries():
        worker = threading.Thread(target=reserve)
        worker.start()
        worker.join(timeout=5)
        return real_entries()

    monkeypatch.setattr(storage, "entries", slow_entries)
    storage.recount()

    assert admitted.is_set()  # reserved while the scan ran


def test_bytes_settled_during_a_recount_scan_are_not_lost(tmp_path, monkeypatch):
    storage = AnonymousStorage(tmp_path)
    real_entries = storage.entries

    def entries_then_a_turn_settles():
        found = real_entries()  # the turn's write lands after its file was scanned
        storage.settle(storage.reserve(500), 500)
        return found

    monkeypatch.setattr(storage, "entries", entries_then_a_turn_settles)

    assert storage.recount() == 500
    assert storage.used == 500 and storage.reserved == 0
