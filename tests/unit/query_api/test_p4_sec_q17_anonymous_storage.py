# component: p4_security_test_suite
# role: anonymous_storage_quota_retention_verification_gate
# consumes: guardian/shared/anonymous_storage.py, guardian/shared/anonymous_sweep.py,
#           guardian/shared/anonymous_session.py, guardian/query_api/service.py,
#           guardian/query_api/sse_response.py
# produces: pytest_results
# db_role: none

"""Q17-P (P4-SEC F10b R2-2): anonymous storage has a quota and a retention
period (security backlog §14, approved 2026-10-21).

- Retention: an anonymous session's files are deleted 24 h after the last
  write, at query_api's startup sweep and then every 5 minutes; temporary
  files after 1 h; nothing outside the anonymous directories or without an
  anonymous name.
- Per session: a session file of 1 MiB or more isn't continued (a new ID).
- Global: at most 1 GiB, strict. A turn reserves an upper bound of its
  bytes before its commit point; one that doesn't fit is a 503 with
  Retry-After 600 and writes nothing. Concurrent turns can't jointly pass it.

The acceptance cases are numbered as in backlog §14 (case 7 as amended there:
an independent sweeper thread, not a per-turn throttle). Synthetic data only;
query_api in the production layout under tmp_path (the F10b fixture)."""

import json
import os
import threading
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from guardian.query_api import service as query_service
from guardian.shared import anonymous_storage, anonymous_sweep, query_pipeline
from guardian.shared.anonymous_session import (
    ANONYMOUS_SESSION_HEADER,
    SESSION_FILE_CAP_BYTES,
    new_anonymous_session_id,
    resolve_anonymous_session_id,
)
from guardian.shared.anonymous_storage import (
    GLOBAL_CAP_BYTES,
    AnonymousStorage,
    AnonymousStorageFull,
    storage_for,
    turn_bound,
)
from guardian.shared.anonymous_sweep import (
    RETENTION_S,
    SWEEP_INTERVAL_S,
    TMP_RETENTION_S,
    AnonymousSweeper,
    sweep,
)
from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID
from guardian.shared.query_session import get_session_lock
from tests.unit.query_api import test_p4_sec_f10b_anonymous_storage as f10b

env = f10b.env  # query_api + auth_api, the production layout under tmp_path
snapshot = f10b.snapshot
QUERY = "relativity"


def turn(env, session_id=None, query=QUERY):
    """One anonymous turn, under its own client ID (the 10/min limiter)."""
    body = {"query": query, "tenant_id": f10b.TENANT, "session_id": session_id}
    return env.query.post("/query/stream", json=body, headers={"x-client-id": uuid.uuid4().hex})


def started(env, query=QUERY):
    response = turn(env, query=query)
    assert response.status_code == 200
    return response.headers[ANONYMOUS_SESSION_HEADER]


def paths(env, sid):
    return env.sessions / f"anonymous~{sid}.json", env.records / f"trajectory_{sid}.jsonl"


def age(path, seconds, now):
    os.utime(path, (now - seconds, now - seconds))


def bound_for(sid, query=QUERY):
    truncated = query[: query_pipeline.L_OBS_MAX_CHARS]
    return turn_bound(sid, query_pipeline._search_engine.text_search(truncated, top_k=5), truncated)


def reservation_for(env, sid, query=QUERY):
    """What a turn on sid reserves: its bound plus its session file's size,
    for the logger's tmp copy of that file (review)."""
    return bound_for(sid, query) + paths(env, sid)[0].stat().st_size


def test_the_approved_values():
    assert (RETENTION_S, TMP_RETENTION_S) == (24 * 3600, 3600)
    assert SWEEP_INTERVAL_S <= 300
    assert SESSION_FILE_CAP_BYTES == 1 << 20 and GLOBAL_CAP_BYTES == 1 << 30
    assert anonymous_storage.RETRY_AFTER_S == 600


# --------------------------------------------------------------- retention


def test_1_a_session_is_kept_until_24_hours_after_its_last_write(env):
    sid = started(env)
    session, records = paths(env, sid)
    storage, now = storage_for(), time.time()
    for path in (session, records):
        age(path, RETENTION_S - 1, now)
    assert sweep(storage, now).files_deleted == 0
    assert session.exists() and records.exists()

    used = storage.used
    for path in (session, records):
        age(path, RETENTION_S + 1, now)
    report = sweep(storage, now)

    assert (report.sessions_deleted, report.files_deleted) == (1, 2)
    assert not session.exists() and not records.exists()
    assert storage.used == used - report.bytes_deleted


def test_1_the_newer_of_a_sessions_two_files_decides(env):
    sid = started(env)
    session, records = paths(env, sid)
    now = time.time()
    age(session, RETENTION_S + 60, now)
    age(records, RETENTION_S - 60, now)  # written more recently: the session stays

    assert sweep(storage_for(), now).files_deleted == 0
    assert session.exists() and records.exists()


def test_2_an_expired_session_cannot_be_continued(env):
    sid = started(env)
    now = time.time()
    for path in paths(env, sid):
        age(path, RETENTION_S + 1, now)
    sweep(storage_for(), now)

    response = turn(env, session_id=sid)

    assert response.status_code == 200
    assert response.headers[ANONYMOUS_SESSION_HEADER] != sid
    assert not any(path.exists() for path in paths(env, sid))  # not recreated


def test_3_orphans_and_temporary_files_go_and_nothing_else_is_touched(env):
    now = time.time()
    env.sessions.mkdir(parents=True)
    env.records.mkdir(parents=True)
    old_orphan = env.records / f"trajectory_{new_anonymous_session_id()}.jsonl"
    new_orphan = env.records / f"trajectory_{new_anonymous_session_id()}.jsonl"
    lone_session = env.sessions / f"anonymous~{new_anonymous_session_id()}.json"
    old_tmp = env.sessions / f"anonymous~{new_anonymous_session_id()}.json.{'a' * 32}.tmp"
    new_tmp = env.sessions / f"anonymous~{new_anonymous_session_id()}.json.{'b' * 32}.tmp"
    records_tmp = env.records / "half-written.tmp"
    stranger = env.records / "notes.txt"  # counted, never deleted
    not_anonymous = env.sessions / "s-1.json"  # no anonymous name: never touched
    for path in (
        old_orphan,
        new_orphan,
        lone_session,
        old_tmp,
        new_tmp,
        records_tmp,
        stranger,
        not_anonymous,
    ):
        path.write_text("{}\n")
    for path in (old_orphan, lone_session, stranger, not_anonymous):
        age(path, RETENTION_S + 1, now)
    age(old_tmp, TMP_RETENTION_S + 1, now)
    age(new_tmp, TMP_RETENTION_S - 1, now)
    age(records_tmp, TMP_RETENTION_S + 1, now)
    for directory in ("tenants/t-1/atdp_trajectories", "quarantine/run-1"):
        path = env.root / "memory" / "long_term" / directory / "anonymous~x.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        age(path, RETENTION_S * 10, now)
    outside = snapshot(env.tenants) | snapshot(env.root / "memory" / "long_term" / "quarantine")

    report = sweep(AnonymousStorage(), now)

    assert not old_orphan.exists() and not lone_session.exists()
    assert not old_tmp.exists() and not records_tmp.exists()
    assert new_orphan.exists() and new_tmp.exists()
    assert stranger.exists() and not_anonymous.exists()
    assert report.files_deleted == 4
    after = snapshot(env.tenants) | snapshot(env.root / "memory" / "long_term" / "quarantine")
    assert after == outside


# ---------------------------------------------------------- per-session cap


def _pad(path, size):
    with open(path, "ab") as handle:  # trailing whitespace: still valid JSON
        handle.write(b" " * (size - path.stat().st_size))
    assert path.stat().st_size == size


def test_4_a_session_file_under_one_mib_is_continued(env):
    sid = started(env)
    _pad(paths(env, sid)[0], SESSION_FILE_CAP_BYTES - 1)

    response = turn(env, session_id=sid)

    assert response.status_code == 200 and response.headers[ANONYMOUS_SESSION_HEADER] == sid


def test_4_a_session_file_of_one_mib_starts_a_new_session(env):
    sid = started(env)
    session = paths(env, sid)[0]
    _pad(session, SESSION_FILE_CAP_BYTES)
    before = session.read_bytes()

    response = turn(env, session_id=sid)

    assert response.status_code == 200 and response.headers[ANONYMOUS_SESSION_HEADER] != sid
    assert session.read_bytes() == before


def test_4_the_resolver_alone(tmp_path):
    sid = new_anonymous_session_id()
    session = tmp_path / f"anonymous~{sid}.json"
    session.write_bytes(b" " * (SESSION_FILE_CAP_BYTES - 1))
    assert resolve_anonymous_session_id(sid, tmp_path) == sid
    session.write_bytes(b" " * SESSION_FILE_CAP_BYTES)
    assert resolve_anonymous_session_id(sid, tmp_path) != sid


# --------------------------------------------------------------- global cap


def test_5_a_turn_whose_bound_fits_exactly_is_admitted(env):
    sid = started(env)
    storage = storage_for()
    used = storage.used
    storage.cap = used + reservation_for(env, sid)

    response = turn(env, session_id=sid)

    assert response.status_code == 200
    assert used < storage.used <= storage.cap and storage.reserved == 0


def test_5_one_byte_more_is_a_503_that_writes_nothing(env):
    sid = started(env)
    storage = storage_for()
    storage.cap = storage.used + reservation_for(env, sid) - 1
    before = snapshot(env.anonymous)

    response = turn(env, session_id=sid)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "600"
    assert response.json() == {"detail": "anonymous storage full"}
    assert snapshot(env.anonymous) == before
    assert storage.reserved == 0


def test_5_with_no_byte_left_nothing_runs(env, monkeypatch):
    sid = started(env)
    storage = storage_for()
    calls = []
    monkeypatch.setattr(query_pipeline, "guarded_turn", lambda **_: calls.append("guard"))
    monkeypatch.setattr(
        query_pipeline._search_engine, "text_search", lambda *a, **k: calls.append("search")
    )
    storage.cap = storage.used
    before = snapshot(env.anonymous)

    response = turn(env, session_id=sid)

    assert response.status_code == 503 and response.headers["Retry-After"] == "600"
    assert calls == [] and snapshot(env.anonymous) == before


def test_5_a_new_session_is_refused_the_same_way(env):
    storage_for().cap = storage_for().used
    response = turn(env)
    assert response.status_code == 503 and not env.sessions.exists()


def test_6_authenticated_turns_ignore_the_anonymous_quota(env):
    env.register("owner@example.com")
    storage_for().cap = 0  # anonymous storage "full"

    response = env.query.post(
        "/query/stream",
        json={"query": QUERY, "session_id": "s-1"},
        headers={**env.headers("owner@example.com"), "x-client-id": "owner"},
    )

    assert response.status_code == 200
    assert ANONYMOUS_SESSION_HEADER not in response.headers


@pytest.mark.parametrize(
    "query",
    [
        QUERY,
        'relativité ✓ 😀 "quoted" \\ relativity',
        "mail a@b.co or call 555-1234, card 4111111111111111, relativity",
        "relativity " * 400,  # over 4,000 characters: truncated
    ],
)
def test_the_bound_covers_what_a_turn_writes(env, query, caplog):
    sid = started(env, query)
    storage = storage_for()
    files = paths(env, sid)
    before = sum(path.stat().st_size for path in files)
    used = storage.used

    assert turn(env, session_id=sid, query=query).status_code == 200

    written = sum(path.stat().st_size for path in files) - before
    assert 0 < written <= bound_for(sid, query)
    assert storage.used - used == written
    assert "over its" not in caplog.text


# ------------------------------------------------ concurrent admission boundary


@pytest.mark.parametrize("room, admitted", [(1.5, 1), (2, 2), (0.99, 0)])
def test_concurrent_reservations_never_pass_the_cap(tmp_path, room, admitted):
    storage = AnonymousStorage(tmp_path)
    nbytes = 10_000
    storage.cap = storage.used + int(room * nbytes)
    barrier = threading.Barrier(8)
    outcomes = []

    def reserve():
        barrier.wait()
        try:
            outcomes.append(storage.reserve(nbytes))
        except AnonymousStorageFull:
            outcomes.append(None)

    threads = [threading.Thread(target=reserve) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(1 for outcome in outcomes if outcome) == admitted
    assert storage.used + storage.reserved <= storage.cap


def test_concurrent_turns_never_pass_the_cap(env):
    """Real turns under the route: room for exactly one bound."""
    sids = [started(env) for _ in range(4)]
    storage = storage_for()
    storage.cap = storage.used + max(reservation_for(env, sid) for sid in sids) + 1
    barrier, statuses = threading.Barrier(len(sids)), []

    def go(sid):
        barrier.wait()
        statuses.append(turn(env, session_id=sid).status_code)

    threads = [threading.Thread(target=go, args=(sid,)) for sid in sids]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(statuses).count(200) == 1 and statuses.count(503) == len(sids) - 1
    assert storage.used <= storage.cap and storage.reserved == 0


# ------------------------------------------------------------------ sweeper


def test_7_the_sweeper_sweeps_at_start_then_on_its_interval(tmp_path):
    sweeper = AnonymousSweeper(AnonymousStorage(tmp_path), interval_s=3600)
    sweeper.start()
    try:
        assert sweeper.sweeps == 1  # the startup sweep, done before start returns
    finally:
        sweeper.stop()

    sweeper = AnonymousSweeper(AnonymousStorage(tmp_path), interval_s=0.02)
    sweeper.start()
    deadline = time.time() + 5
    while sweeper.sweeps < 4 and time.time() < deadline:
        time.sleep(0.01)
    sweeper.stop()
    assert sweeper.sweeps >= 4
    count = sweeper.sweeps
    time.sleep(0.1)
    assert sweeper.sweeps == count  # stopped


def test_7_a_failing_sweep_does_not_stop_the_sweeper(tmp_path, monkeypatch):
    def broken(*_):
        raise OSError("disk gone")

    monkeypatch.setattr(anonymous_sweep, "sweep", broken)
    sweeper = AnonymousSweeper(AnonymousStorage(tmp_path), interval_s=0.02)
    sweeper.start()
    deadline = time.time() + 5
    while sweeper.sweeps < 3 and time.time() < deadline:
        time.sleep(0.01)
    sweeper.stop()
    assert sweeper.sweeps >= 3


def test_8_a_session_written_after_the_sweep_listed_it_is_kept(env):
    sid = started(env)
    session, records = paths(env, sid)
    now = time.time()
    for path in (session, records):
        age(path, RETENTION_S + 1, now)
    lock = get_session_lock(ANONYMOUS_TENANT_ID, sid, None, True)
    lock.acquire()  # a turn of this session is writing
    try:
        worker = threading.Thread(target=sweep, args=(storage_for(), now))
        worker.start()
        time.sleep(0.3)
        assert session.exists()  # the sweep waits for the session's lock
        os.utime(session, (now, now))  # the turn's write
    finally:
        lock.release()
    worker.join(timeout=10)

    assert session.exists() and records.exists()


def test_9_query_api_startup_runs_one_sweep_and_shutdown_stops_it(anonymous_sweeper_root):
    old = anonymous_sweeper_root / f"anonymous~{new_anonymous_session_id()}.json"
    old.write_text(json.dumps({"steps": []}))
    age(old, RETENTION_S + 1, time.time())

    with TestClient(query_service.app):
        active = anonymous_sweep._ACTIVE
        assert active is not None and active.sweeps == 1
        assert active.interval_s == SWEEP_INTERVAL_S
        assert not old.exists()  # deleted by the startup sweep

    assert anonymous_sweep._ACTIVE is None
