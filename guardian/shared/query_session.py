# component: shared_mimo_hub
# role: query_session_lock_and_sse_replay
# consumes: guardian/shared/atdp_logger.py, guardian/shared/path_lock.py,
#           guardian/shared/session_owner.py
# produces: get_session_lock, claim_session, format_sse, replay_persisted_turn
# db_role: posix_atomic_file_backed

"""The query pipeline's per-session concerns, split out of
query_pipeline.py: the lock that serializes a session file's writers, the
W3C SSE framing, and Last-Event-ID reconnection replay (HERA-019).

A turn is one or more logged steps: the retrieval hop (hidden_state hop 0)
and, when the governed worker runs (Phase 4 P4-1), its hop over the
retrieved evidence (hop 1). Replay therefore returns the rest of the
interrupted turn, not a single step.

Phase 4 P4-S5: a session belongs to one user (session_owner). A turn claims
its session (claim_session) before it retrieves or asks the model, and a
replay checks the same rule before it reads a step, so a caller who may
not use the session is refused before anything runs or is written."""

import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from guardian.shared.atdp_logger import read_session_owner, session_file_path, stamp_tenant_id
from guardian.shared.path_lock import path_lock_key
from guardian.shared.session_owner import check_session_user, open_owned_session

# Each request builds its own ATDPTrajectoryLogger against the same
# session file (reopening/reloading from disk — see
# ATDPTrajectoryLogger._load_existing_sequence). Two requests for the
# same session_id doing that truly concurrently can race: both load the
# same on-disk state before either writes, both compute the same next
# step_id, and the second _persist_atomic() silently clobbers the
# first's step (a lost update — os.replace() itself never corrupts the
# file, but the two requests' steps don't both survive).
#
# A lock keyed per session FILE (not one process-wide lock) serializes
# exactly the requests that contend for the same file, in every storage
# mode: by default each tenant has its own session directory
# (HERA-023-SUB-0), so two tenants reusing a session_id never queue behind
# each other, while with a storage_dir override they share one file and so
# share one lock. This dict grows by one entry per unique file ever seen
# for the life of the process — acceptable for this demo-scope pipeline; a
# long-running production deployment would want eviction, which is out of
# scope for this fix.
_session_locks: Dict[str, threading.Lock] = {}
_session_locks_guard = threading.Lock()


@dataclass
class _Claim:
    """A new session whose first turn is running: the owner it will have
    (None for an anonymous one) and how many of its turns are running."""

    owner: Optional[str]
    turns: int = 0


# P4-S5: lock key -> _Claim. Read and changed only under that session's lock.
_pending_claims: Dict[str, _Claim] = {}


def get_session_lock(
    tenant_id: str,
    session_id: str,
    storage_dir: Optional[Union[str, Path]] = None,
    anonymous: bool = False,  # P4-S5: the anonymous~ file has its own lock
) -> threading.Lock:
    key = path_lock_key(session_file_path(tenant_id, session_id, storage_dir, anonymous=anonymous))
    with _session_locks_guard:
        if key not in _session_locks:
            _session_locks[key] = threading.Lock()
        return _session_locks[key]


@contextmanager
def claim_session(
    tenant_id: str,
    session_id: str,
    storage_dir: Optional[Union[str, Path]],
    user_id: Optional[str],
    authenticated: bool,
) -> Iterator[None]:
    """P4-S5: hold the session for one turn. On entry, under the session
    lock, SessionOwnershipError (SessionUserError) if the caller may not use
    it (session_owner.check_session_user), so the turn runs nothing. A new
    session whose first turn is already running counts as its claimant's
    (an anonymous first turn's, as unbound; review #1): another user racing
    to start the same session_id is refused here too, and the same user's
    concurrent turns share the claim. A claim on a new session lasts until
    the turn ends, whether it wrote or failed; it writes nothing, so a
    failed first turn leaves no session. Reads only the owner peek
    (read_session_owner), the same one the write's re-check uses
    (open_owned_session). In-process, like the session lock. An anonymous
    caller's session is its anonymous~ file (session_owner)."""
    anonymous = not authenticated
    path = session_file_path(tenant_id, session_id, storage_dir, anonymous=anonymous)
    key = path_lock_key(path)
    lock = get_session_lock(tenant_id, session_id, storage_dir, anonymous)
    with lock:
        on_disk, owner = read_session_owner(path, stamp_tenant_id(tenant_id, anonymous), session_id)
        pending = None if on_disk else _pending_claims.get(key)
        exists = on_disk or pending is not None
        if pending is not None:
            owner = pending.owner
        check_session_user(session_id, owner, exists, user_id, authenticated)
        if not on_disk:
            claim = _pending_claims.setdefault(key, _Claim(user_id if authenticated else None))
            claim.turns += 1
    try:
        yield
    finally:
        if not on_disk:
            with lock:
                claim.turns -= 1
                if claim.turns == 0:
                    del _pending_claims[key]


def format_sse(step_dict: dict, event_id: Any) -> str:
    """W3C-standard SSE event framing (event/data/id lines). The `id:`
    line is what makes SSE Last-Event-ID reconnection recovery possible
    at all — a browser EventSource only sends that header back on
    reconnect if a previous event actually carried an id."""
    return f"event: step\ndata: {json.dumps(step_dict)}\nid: {event_id}\n\n"


def _hop(step: dict) -> int:
    hidden_state = step.get("hidden_state")
    return hidden_state.get("hop", 0) if isinstance(hidden_state, dict) else 0


def replay_persisted_turn(
    session_id: str,
    tenant_id: str,
    storage_dir: Optional[Union[str, Path]],
    last_event_id: str,
    user_id: Optional[str],
) -> List[dict]:
    """SSE reconnection recovery (W3C Last-Event-ID): if this session
    already has a persisted step immediately after the cursor the client
    last received — e.g. the server produced and logged it, but the
    connection dropped before those bytes reached the client — replay
    that exact already-logged step, and the rest of its turn (the steps
    after it, up to the next turn's hop 0), instead of running a brand new
    turn, so a reconnect can neither duplicate work nor skip a step the
    client never actually saw. Returns [] (proceed with a normal new turn)
    if last_event_id isn't a parseable cursor, no such step exists yet,
    or the step belongs to a different tenant.

    By default ATDPTrajectoryLogger keeps each tenant's sessions in that
    tenant's own directory (HERA-023-SUB-0), but with a storage_dir
    override every tenant's files share one directory keyed by
    session_id alone — a client-chosen string with no uniqueness
    guarantee across tenants. The logger itself refuses to reopen a file
    stamped with another tenant (SessionOwnershipError, a
    PermissionError), and the tenant_id check below is kept as a second
    guard: a caller who supplied (or guessed) another tenant's
    session_id can never replay that tenant's already-logged step back
    to themselves, including its injected memory_context/profile data.

    P4-S5: only for an authenticated caller (stream_query_trajectory), who
    must be allowed to use the session (session_owner): another user's
    session, or an unbound one, raises SessionUserError before any step is
    read, whatever the cursor. The session is read under its lock, like
    every other reader and writer here (review round two, #4); the steps
    are then served from the loaded copy."""
    with get_session_lock(tenant_id, session_id, storage_dir):
        trajectory_logger = open_owned_session(tenant_id, session_id, storage_dir, user_id, True)
    try:
        cursor = int(last_event_id)
    except (TypeError, ValueError):
        return []
    first_step_id = cursor + 1
    if not (0 <= first_step_id < trajectory_logger.step_count):
        return []
    steps: List[dict] = []
    for step_id in range(first_step_id, trajectory_logger.step_count):
        step = trajectory_logger.get_step(step_id)
        if steps and _hop(step) == 0:
            break
        if step.get("metadata", {}).get("tenant_id") != tenant_id:
            break
        steps.append(step)
    return steps
