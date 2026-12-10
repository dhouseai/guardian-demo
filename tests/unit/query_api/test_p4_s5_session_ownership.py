# component: query_api_test_suite
# role: p4_s5_session_ownership_verification
# consumes: guardian/query_api/service.py, guardian/query_api/sse_response.py,
#           guardian/shared/query_pipeline.py, guardian/shared/query_session.py,
#           guardian/shared/session_owner.py, guardian/shared/atdp_logger.py,
#           guardian/shared/verified_run.py
# produces: pytest_p4_s5_results
# db_role: none

"""Phase 4 P4-S5: a query session belongs to one authenticated user in one
tenant, (tenant_id, session_id, user_id). Decisions S5-D1 to S5-D9 (Phase 4 doc).

The cases that ran a real ModelHost behind P4-S4's b11228 stand-in went with
the model host's server half (D-0); these are the ones that need no model."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from guardian.shared import atdp_logger, query_session
from guardian.shared.anonymous_session import new_anonymous_session_id
from guardian.shared.atdp_logger import (
    ATDPTrajectoryLogger,
    SessionOwnershipError,
    read_session_owner,
)
from guardian.shared.path_lock import path_lock_key
from guardian.shared.query_pipeline import stream_query_trajectory
from guardian.shared.query_session import claim_session
from guardian.shared.session_owner import (
    ANONYMOUS_CALLER,
    NO_AUTHENTICATED_USER,
    OWNED_BY_ANOTHER_USER,
    UNBOUND_SESSION,
    SessionUserError,
    check_session_user,
)

T, T2 = "p4-s5-tenant-t", "p4-s5-tenant-t2"
LONG_TERM = Path(__file__).resolve().parents[3] / "memory" / "long_term"
# P4-SEC F10b: an anonymous turn runs under an ID HERA issued, never the body's s-1
ANONYMOUS_SID = new_anonymous_session_id()
ANONYMOUS_FILE = f"{atdp_logger.ANONYMOUS_PREFIX}{ANONYMOUS_SID}"  # its session file's name


# ------------------------------------------------------------------ helpers
def turn(storage, session="s-1", tenant="tenant-a", user="user-a", **kwargs):
    """One pipeline turn's SSE events; authenticated unless told otherwise."""
    kwargs.setdefault("authenticated", True)

    async def collect():
        return [
            chunk
            async for chunk in stream_query_trajectory(
                "relativity", tenant, session, storage_dir=storage, user_id=user, **kwargs
            )
        ]

    return [json.loads(c.split("\ndata: ")[1].split("\nid: ")[0]) for c in asyncio.run(collect())]


def payload(storage, session="s-1"):
    return json.loads((Path(storage) / f"{session}.json").read_text(encoding="utf-8"))


def snapshot(*roots):
    """Every file under roots, by path: its bytes."""
    return {
        p: p.read_bytes() for root in roots if root.exists() for p in root.rglob("*") if p.is_file()
    }


def refused(exc_info, reason):
    return exc_info.value.reason == reason and isinstance(exc_info.value, SessionOwnershipError)


# ------------------------------------------------------------- the rule
@pytest.mark.parametrize(
    "owner, exists, user, authenticated, reason",
    [
        (None, False, "a", True, None),  # a new session: the caller will own it
        ("a", True, "a", True, None),  # the owner continues
        ("b", True, "a", True, OWNED_BY_ANOTHER_USER),
        (None, True, "a", True, UNBOUND_SESSION),  # legacy: never claimed
        (None, False, None, True, NO_AUTHENTICATED_USER),
        (None, False, "", True, NO_AUTHENTICATED_USER),
        ("a", True, "a", False, ANONYMOUS_CALLER),  # an anonymous body can't name the owner
        (None, True, "anonymous", False, None),  # the anonymous contract, unchanged
        (None, False, "anonymous", False, None),
    ],
)
def test_check_session_user(owner, exists, user, authenticated, reason):
    if reason is None:
        check_session_user("s", owner, exists, user, authenticated)
        return
    with pytest.raises(SessionUserError) as exc_info:
        check_session_user("s", owner, exists, user, authenticated)
    assert refused(exc_info, reason)


# ----------------------------------------------------- the pipeline (S5-D2)


def test_anonymous_sessions_stay_unbound_and_usable_anonymously(tmp_path, monkeypatch):
    """The Milestone 17 contract holds in the anonymous namespace: no owner."""
    monkeypatch.delenv("GUARDIAN_MODEL_HOST_URL", raising=False)
    turn(tmp_path, ANONYMOUS_SID, user="anonymous", authenticated=False)
    turn(tmp_path, ANONYMOUS_SID, user="anonymous", authenticated=False)
    anonymous = payload(tmp_path, ANONYMOUS_FILE)
    assert "user_id" not in anonymous and anonymous["step_count"] == 2
    assert atdp_logger.session_file_path("t", "s", anonymous=True).name == "anonymous~s.json"
    assert atdp_logger.session_file_path("t", "s").name == "s.json"


def test_an_anonymous_first_turn_claims_only_its_own_file(tmp_path):
    """Review #1, under round two's #2: an anonymous first turn claims its
    anonymous~ file (shared by concurrent anonymous turns, released at the
    end), and never the authenticated session with the same session_id."""
    anonymous_key = path_lock_key(
        atdp_logger.session_file_path("tenant-a", "s-1", tmp_path, anonymous=True)
    )
    with claim_session("tenant-a", "s-1", tmp_path, "anonymous", False):
        assert query_session._pending_claims[anonymous_key].owner is None
        with claim_session("tenant-a", "s-1", tmp_path, "anonymous", False):
            assert query_session._pending_claims[anonymous_key].turns == 2
        with claim_session("tenant-a", "s-1", tmp_path, "user-a", True):
            pass  # the user's s-1 is another file: not blocked
    assert anonymous_key not in query_session._pending_claims
    assert list(Path(tmp_path).iterdir()) == []  # a claim writes nothing


def test_the_owner_peek_reads_the_top_level_only(tmp_path, monkeypatch):
    """Review #4/#5: the claim reads the owner without rebuilding a step."""
    legacy = ATDPTrajectoryLogger("s-1", "tenant-a", storage_dir=tmp_path)
    legacy.user_id = "user-a"
    legacy.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})

    def no_steps(*args, **kwargs):
        raise AssertionError("a step was rebuilt")

    monkeypatch.setattr(atdp_logger.ATDPStep, "__init__", no_steps)
    path = Path(tmp_path) / "s-1.json"
    assert read_session_owner(path, "tenant-a", "s-1") == (True, "user-a")
    with claim_session("tenant-a", "s-1", tmp_path, "user-a", True):
        pass
    with pytest.raises(SessionOwnershipError, match="another tenant"):
        read_session_owner(path, "tenant-b", "s-1")


# ------------------------------------------------------- the race (S5-D8)


# ------------------------------------------------------ the route (JWT)


# ------------------------------------------------- code review, round two


def test_every_write_re_reads_the_owner(tmp_path, monkeypatch):
    """Review round two, #5: no timestamp shortcut; one owner read per write,
    even when nothing changed on disk."""
    logger = ATDPTrajectoryLogger("s-1", "tenant-a", storage_dir=tmp_path)
    logger.user_id = "user-a"
    logger.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
    reads, peek = [], atdp_logger.read_session_owner

    def counted(*args):
        reads.append(args)
        return peek(*args)

    monkeypatch.setattr(atdp_logger, "read_session_owner", counted)
    for _ in range(3):
        logger.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
    logger.update_late_bound_reward(0, 0.5)
    assert len(reads) == 4


@pytest.mark.parametrize("platform, survives", [("nt", True), ("posix", False)])
def test_a_brief_sharing_violation_is_retried_on_windows_only(
    tmp_path, monkeypatch, platform, survives
):
    """A replace refused while another logger has the file open is retried
    (Windows); on POSIX a PermissionError is real and raised at once."""
    logger = ATDPTrajectoryLogger("s-1", "tenant-a", storage_dir=tmp_path)
    logger.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
    replace, refusals = atdp_logger.os.replace, []

    def busy_twice(*args):
        if len(refusals) < 2:
            refusals.append(args)
            raise PermissionError(13, "Access is denied")
        return replace(*args)

    monkeypatch.setattr(atdp_logger.os, "replace", busy_twice)
    # The logger's own platform flag, never the global os.name, which Path() reads.
    monkeypatch.setattr(atdp_logger, "ON_WINDOWS", platform == "nt")
    if survives:
        logger.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
        assert payload(tmp_path)["step_count"] == 2 and len(refusals) == 2
    else:
        with pytest.raises(PermissionError):
            logger.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
        assert len(refusals) == 1


def _on_disk_size(obj) -> int:
    text = json.dumps(obj, indent=2)  # as ATDPTrajectoryLogger writes it, in text mode
    return len(text.encode()) + text.count(chr(10)) * (len(os.linesep) - 1)


def test_an_owner_stamped_without_changing_size_or_mtime_is_still_kept(tmp_path):
    """Review round two, #5: the rewrite a (mtime, size) shortcut misses (a
    coarse-timestamp filesystem): another writer stamps user-b, same size,
    same mtime. The cached logger's next write still keeps user-b."""
    cached = ATDPTrajectoryLogger("s-1", "tenant-a", storage_dir=tmp_path)
    cached.log_step("o" * 60, {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
    path = Path(tmp_path) / "s-1.json"
    stat, data = os.stat(path), json.loads(path.read_text(encoding="utf-8"))
    data["user_id"] = "user-b"
    data["steps"][0]["observation"] = "o" * (60 - (_on_disk_size(data) - stat.st_size))
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert (os.stat(path).st_mtime_ns, os.stat(path).st_size) == (stat.st_mtime_ns, stat.st_size)
    cached.update_late_bound_reward(0, 0.5)
    assert payload(tmp_path)["user_id"] == "user-b"


@pytest.mark.parametrize("platform, survives", [("nt", True), ("posix", False)])
def test_a_brief_sharing_violation_on_load_is_retried_on_windows_only(
    tmp_path, monkeypatch, platform, survives
):
    """Review round three, #2: opening a session another writer is replacing
    is retried like the owner peek, not surfaced as a 403 that looks like an
    ownership refusal. On POSIX a PermissionError is real and raised at once."""
    first = ATDPTrajectoryLogger("s-1", "tenant-a", storage_dir=tmp_path)
    first.user_id = "user-a"
    first.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})
    read, refusals = atdp_logger._read_text, []

    def busy_twice(path):
        if len(refusals) < 2:
            refusals.append(path)
            raise PermissionError(13, "Access is denied")
        return read(path)

    monkeypatch.setattr(atdp_logger, "_read_text", busy_twice)
    monkeypatch.setattr(atdp_logger, "ON_WINDOWS", platform == "nt")
    if survives:
        reopened = ATDPTrajectoryLogger("s-1", "tenant-a", storage_dir=tmp_path)
        assert (reopened.user_id, reopened.step_count, len(refusals)) == ("user-a", 1, 2)
    else:
        with pytest.raises(PermissionError) as exc_info:
            ATDPTrajectoryLogger("s-1", "tenant-a", storage_dir=tmp_path)
        assert not isinstance(exc_info.value, SessionOwnershipError) and len(refusals) == 1
