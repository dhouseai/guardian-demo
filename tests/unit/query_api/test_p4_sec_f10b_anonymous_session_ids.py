# component: p4_security_test_suite
# role: anonymous_session_id_contract_verification_gate
# consumes: guardian/query_api/service.py, guardian/query_api/sse_response.py,
#           guardian/shared/anonymous_session.py, guardian/shared/query_pipeline.py,
#           tests/unit/query_api/test_p4_sec_f10b_anonymous_storage.py
# produces: pytest_results
# db_role: none

"""P4-SEC F10b decision #4: HERA issues every anonymous session's ID.

A new anonymous session gets a cryptographically random ID, returned in the
X-HERA-Session-Id response header; sending it back continues that session.
A client-chosen value never selects, claims or creates an anonymous
session: two callers sending the same value get separate sessions, and a
well-formed but unissued ID, a near-miss of another session's ID, or the
name of a file from before the contract all start a new session instead.
Validation is unchanged (decision #7): unsafe IDs and a missing tenant_id
are still 400s. Authenticated sessions keep their own IDs. Synthetic
identities only; the production layout under tmp_path (env).

One contract for every caller (the F04 follow-up): the pipeline refuses an
anonymous turn under an ID that wasn't resolved (it never issues one
itself), and resolution checks the file the writer opens, for the same
storage_dir."""

import asyncio
import json

import pytest

from guardian.shared import anonymous_session
from guardian.shared.anonymous_session import (
    ANONYMOUS_SESSION_HEADER,
    ISSUED_ID_PREFIX,
    UnissuedAnonymousSessionId,
    is_issued_anonymous_id,
    new_anonymous_session_id,
    resolve_anonymous_session_id,
    stream_session,
)
from guardian.shared.atdp_logger import ATDPTrajectoryLogger
from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID, ANONYMOUS_USER_ID, session_file_path
from guardian.shared.query_pipeline import _run_pipeline_sync, stream_query_trajectory
from tests.unit.query_api import test_p4_sec_f10b_anonymous_storage as f10b

env = f10b.env  # the production layout under tmp_path; query_api + auth_api
files, read, snapshot = f10b.files, f10b.read, f10b.snapshot


def issued(response):
    return response.headers[ANONYMOUS_SESSION_HEADER]


def step_count(env, session_id):
    return read(env.sessions / f"anonymous~{session_id}.json")["step_count"]


def test_a_new_anonymous_session_gets_a_server_issued_id(env):
    response = env.anonymous_turn(session_id="my-chosen-id")

    assert response.status_code == 200
    sid = issued(response)
    assert is_issued_anonymous_id(sid) and sid != "my-chosen-id"
    assert step_count(env, sid) == 1
    assert [p for p in files(env.root) if "my-chosen-id" in p] == []


def test_the_issued_id_continues_its_session(env):
    sid = issued(env.anonymous_turn(session_id="start"))
    for _ in range(2):
        response = env.anonymous_turn(session_id=sid)
        assert response.status_code == 200 and issued(response) == sid

    assert step_count(env, sid) == 3
    assert len(list(env.sessions.iterdir())) == 1


def test_two_callers_sending_the_same_id_get_separate_sessions(env):
    """The collision the old contract allowed: same body ID, other caller."""
    first = env.anonymous_turn(session_id="chat-1", client="caller-a")
    second = env.anonymous_turn(session_id="chat-1", client="caller-b")

    assert issued(first) != issued(second)
    assert step_count(env, issued(first)) == step_count(env, issued(second)) == 1
    for sid in (issued(first), issued(second)):
        assert len((env.records / f"trajectory_{sid}.jsonl").read_text().splitlines()) == 1


def test_a_fabricated_issued_id_cannot_create_a_session(env):
    """Well-formed but never issued (no session on disk): not claimable."""
    fabricated = new_anonymous_session_id()

    response = env.anonymous_turn(session_id=fabricated)

    assert response.status_code == 200 and issued(response) != fabricated
    assert not (env.sessions / f"anonymous~{fabricated}.json").exists()


def test_a_near_miss_of_another_sessions_id_selects_nothing(env):
    victim = issued(env.anonymous_turn(session_id="victim", client="victim"))
    before = snapshot(env.anonymous)
    near_miss = victim[:-1] + ("A" if victim[-1] != "A" else "B")

    response = env.anonymous_turn(session_id=near_miss, client="attacker")

    assert issued(response) not in (victim, near_miss)
    assert {p: b for p, b in snapshot(env.anonymous).items() if p in before} == before


def test_a_file_named_by_a_client_before_the_contract_is_never_selected(env):
    """An anonymous~ file whose ID a client chose (the old contract) can't
    be continued, and is left as it is."""
    legacy = ATDPTrajectoryLogger("chat-1", "anonymous", anonymous=True)
    legacy.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
    before = legacy.storage_file.read_bytes()

    response = env.anonymous_turn(session_id="chat-1")

    assert issued(response) != "chat-1"
    assert legacy.storage_file.read_bytes() == before


@pytest.mark.parametrize(
    "body", [{"session_id": "../escape"}, {"session_id": "a/b"}, {"tenant_id": ""}]
)
def test_validation_and_its_400s_are_unchanged(env, body):
    """Decision #7: the request's tenant_id and session_id are still
    required and validated; a refusal issues nothing and writes nothing."""
    response = env.anonymous_turn(**body)

    assert response.status_code == 400
    assert ANONYMOUS_SESSION_HEADER not in response.headers
    assert files(env.root) == []


def test_authenticated_sessions_keep_their_ids_and_get_no_header(env):
    env.register("owner@example.com")
    response = env.query.post(
        "/query/stream",
        json={"query": "relativity", "session_id": "my-session"},
        headers={**env.headers("owner@example.com"), "x-client-id": "owner"},
    )

    assert response.status_code == 200
    assert ANONYMOUS_SESSION_HEADER not in response.headers
    assert any(p.endswith("my-session.json") for p in files(env.tenants))


def test_issued_ids_are_random_unique_and_valid_session_ids():
    ids = {new_anonymous_session_id() for _ in range(2000)}

    assert len(ids) == 2000
    for sid in ids:
        assert sid.startswith(ISSUED_ID_PREFIX) and len(sid) == len(ISSUED_ID_PREFIX) + 43
        assert is_issued_anonymous_id(sid)
    assert not is_issued_anonymous_id("anon-short")
    assert resolve_anonymous_session_id("../escape") == "../escape"  # left for the 400


def test_browsers_can_read_the_session_header(env):
    response = env.query.post(
        "/query/stream",
        json={"query": "relativity", "tenant_id": f10b.TENANT, "session_id": "s"},
        headers={"Origin": "http://localhost:5173", "x-client-id": "browser"},
    )

    assert response.status_code == 200
    exposed = response.headers["access-control-expose-headers"].lower()
    assert ANONYMOUS_SESSION_HEADER.lower() in exposed


def test_the_openapi_schema_documents_the_session_header():
    """The header is part of the documented contract (consumer-app/openapi)."""
    from guardian.query_api.service import app

    responses = app.openapi()["paths"]["/query/stream"]["post"]["responses"]
    assert ANONYMOUS_SESSION_HEADER in responses["200"]["headers"]


# ------------------------------------------- one contract for every caller
def pipeline_turn(session_id, storage_dir, **kwargs):
    """A direct stream_query_trajectory turn, as a caller other than the route."""

    async def collect():
        return [
            chunk
            async for chunk in stream_query_trajectory(
                "relativity", "victim-tenant", session_id, storage_dir=storage_dir, **kwargs
            )
        ]

    return asyncio.run(collect())


@pytest.mark.parametrize("session_id", ["my-chosen-id", "s-1", "anon-short"])
def test_a_direct_anonymous_turn_under_an_unresolved_id_is_refused(tmp_path, session_id):
    """Skipping resolution can't store anonymous data under a chosen ID, and
    the pipeline issues no replacement (it couldn't return one): a 400."""
    with pytest.raises(UnissuedAnonymousSessionId):
        pipeline_turn(session_id, tmp_path)
    with pytest.raises(UnissuedAnonymousSessionId):
        _run_pipeline_sync("relativity", "victim-tenant", session_id, tmp_path)

    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_a_custom_storage_dir_continues_in_the_file_the_writer_uses(tmp_path):
    """Resolution and the writer use one path (session_file_path) for the
    same storage_dir, and the identity stays the server's anonymous one."""
    sid, headers = stream_session("chosen", False, tmp_path)
    assert is_issued_anonymous_id(sid) and headers == {ANONYMOUS_SESSION_HEADER: sid}
    pipeline_turn(sid, tmp_path, user_id="victim")
    session_file = session_file_path(ANONYMOUS_TENANT_ID, sid, tmp_path, anonymous=True)
    assert session_file.is_file()

    assert stream_session(sid, False, tmp_path) == (sid, headers)  # a continuation
    pipeline_turn(sid, tmp_path, user_id="victim")

    payload = json.loads(session_file.read_text(encoding="utf-8"))
    assert payload["step_count"] == 2 and payload["tenant_id"] == ANONYMOUS_TENANT_ID
    assert "user_id" not in payload
    records_dir = tmp_path / "memory" / "long_term" / "anonymous" / "trajectories"
    records = (records_dir / f"trajectory_{sid}.jsonl").read_text(encoding="utf-8")
    assert [(r["tenant_id"], r["user_id"]) for r in map(json.loads, records.splitlines())] == [
        (ANONYMOUS_TENANT_ID, ANONYMOUS_USER_ID)
    ] * 2
    assert not any("victim" in p.as_posix() for p in tmp_path.rglob("*"))
    assert resolve_anonymous_session_id(sid) != sid  # the default location doesn't have it


def test_an_unissued_id_is_never_looked_up(monkeypatch):
    """The cheap form check runs first: a client's own ID costs no disk access."""

    def no_lookup(*args, **kwargs):
        raise AssertionError("looked up a session file for an unissued ID")

    monkeypatch.setattr(anonymous_session, "session_file_path", no_lookup)

    assert is_issued_anonymous_id(resolve_anonymous_session_id("chat-1"))


# ---------------------------- the Console's first turn: no session ID to send
@pytest.mark.parametrize("session_id", ["", None, "absent"])
def test_a_first_anonymous_turn_needs_no_session_id(env, session_id):
    """A blank or absent session_id starts a new anonymous session under an
    issued ID, returned in the header; sending it back continues it."""
    body = {"query": "relativity", "tenant_id": f10b.TENANT}
    if session_id != "absent":
        body["session_id"] = session_id
    response = env.query.post("/query/stream", json=body, headers={"x-client-id": "first"})

    assert response.status_code == 200
    sid = issued(response)
    assert is_issued_anonymous_id(sid) and step_count(env, sid) == 1
    assert issued(env.anonymous_turn(session_id=sid)) == sid
    assert step_count(env, sid) == 2


def test_a_blank_session_id_still_needs_a_tenant_id(env):
    body = {"query": "relativity", "session_id": ""}
    response = env.query.post("/query/stream", json=body, headers={"x-client-id": "first"})

    assert response.status_code == 400 and ANONYMOUS_SESSION_HEADER not in response.headers
    assert files(env.root) == []


@pytest.mark.parametrize("session_id, status", [("absent", 422), ("", 400)])
def test_a_caller_with_a_token_still_needs_a_session_id(env, session_id, status):
    """Unchanged for authenticated callers: absent is FastAPI's 422, blank
    the pipeline's 400, and neither gets a session header."""
    env.register("owner@example.com")
    body = {"query": "relativity"}
    if session_id != "absent":
        body["session_id"] = session_id
    headers = {**env.headers("owner@example.com"), "x-client-id": "owner"}

    response = env.query.post("/query/stream", json=body, headers=headers)

    assert response.status_code == status
    assert ANONYMOUS_SESSION_HEADER not in response.headers


def test_a_missing_session_id_with_any_token_is_still_the_422(env):
    """Checked before the token, as pydantic did: an invalid token is 422 too."""
    response = env.query.post(
        "/query/stream",
        json={"query": "relativity"},
        headers={"Authorization": "Bearer not-a-token", "x-client-id": "x"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "session_id"]
