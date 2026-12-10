# component: shared_mimo_hub
# role: query_execution_and_stream_pipeline
# consumes: guardian/shared/anonymous_storage.py, guardian/shared/data_proxy.py,
#           guardian/shared/query_session.py,
#           guardian/shared/query_stream_identity.py, guardian/shared/query_worker_hop.py,
#           guardian/shared/query_memory.py, guardian/shared/user_memory.py,
#           guardian/shared/request_cancel.py,
#           guardian/shared/session_owner.py, guardian/shared/acs_client (guard, replay)
# produces: stream_query_trajectory
# db_role: posix_atomic_file_backed

"""SSE query-trajectory pipeline behind query_api's POST /query/stream
(Milestone 7 Phase 3, extended by Milestone 19 and Phase 4 P4-1).

A turn is a retrieval hop (one text_search step, logged via
ATDPTrajectoryLogger and AgenticDataProxy) and, when a model host is
configured and an authenticated caller may summarize, the governed worker
hop over the retrieved evidence (query_worker_hop: the worker role through
the model host, with the host's execution provenance on the logged step).
Both hops run before the turn logs anything. Each step is framed as one SSE event. It is NOT
the full multi-hop ReAct agent loop the master spec's search_worker section describes — a real
policy driving tool selection across up to 12 hops is a much larger scope.

Kept out of guardian/query_api/service.py entirely so that gateway stays
within the Thin Gateway Protocol's 300-line cap (Law #1.1) — the route
there does nothing but wrap this generator in a StreamingResponse.

HERA-019 added verified-JWT capabilities (query_stream_identity), Active
Memory Pyramid context and reconciliation (query_memory) and Last-Event-ID
reconnection recovery (query_session); their public names are re-exported.

P4-SEC F16: every turn (and every replay) is one ACS session with HERA's
Guardian (acs_client.guard): no protected step runs without its decision.
"""

import asyncio
import json
from pathlib import Path
from typing import AsyncIterator, List, Optional, Union

from guardian.shared.acs_client.guard import guarded_turn
from guardian.shared.acs_client.replay import guarded_replay
from guardian.shared.anonymous_storage import admit_anonymous_turn, open_anonymous_turn
from guardian.shared.atdp_logger import require_valid_ids
from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID, ANONYMOUS_USER_ID
from guardian.shared.query_memory import apply_turn_records, turn_memory, turn_record_groups
from guardian.shared.query_session import claim_session
from guardian.shared.query_session import format_sse as _format_sse
from guardian.shared.query_session import get_session_lock as _get_session_lock
from guardian.shared.query_stream_identity import (  # noqa: F401  (re-exported)
    DEFAULT_PERMITTED_TOOLS,
    QueryStreamRequest,
    resolve_authenticated_context,
    resolve_stream_identity,
)
from guardian.shared.query_worker_hop import ask_worker, governed_worker_client, log_worker_step
from guardian.shared.query_worker_hop import refuse_logged_run as _refuse_logged_run
from guardian.shared.request_cancel import CancelToken, run_cancellable
from guardian.shared.search_tools import DEFAULT_SEARCH_ENGINE, L_OBS_MAX_CHARS
from guardian.shared.session_owner import data_proxy_for, open_owned_session
from guardian.shared.user_memory import UserMemoryEngine

_search_engine = DEFAULT_SEARCH_ENGINE


def _run_pipeline_sync(
    query: str,
    tenant_id: str,
    session_id: str,
    storage_dir: Optional[Union[str, Path]],
    user_id: str = "anonymous",
    permitted_tools: Optional[List[str]] = None,
    authenticated: bool = False,
    cancel: Optional[CancelToken] = None,
) -> List[dict]:
    """The actual (blocking) turn — the text_search hop, then the governed
    worker hop when there is one (query_worker_hop) — each logged via ATDP,
    off the event loop (asyncio.to_thread). Returns the logged steps in order.

    HERA-017-SUB-3: each step also goes through AgenticDataProxy (PII
    redaction, zero-trust capability gate, atomic trajectory log) as an
    ADDITIVE side effect that never changes the returned dicts (query_api's
    SSE contract: exactly 7 ATDP fields). The capability gate runs before
    the Guardian is asked anything, the session lock, text_search and any
    write, so a permitted_tools violation is a PermissionError (403) with
    nothing on disk or in the chain (review finding 5); it runs again on the
    query that actually ran, before any write. The worker hop runs
    only for an authenticated caller permitted to summarize, only with
    evidence, and before the turn logs anything, so a worker failure leaves
    nothing persisted and nothing is answered locally.

    NOTE on storage_dir: ATDPTrajectoryLogger treats it as the directory its
    session files live in; AgenticDataProxy as a workspace ROOT it nests
    memory/long_term/tenants/... under (each class's tests assert its shape).

    `authenticated` gates the Active Memory Pyramid entirely: an anonymous
    call's tenant_id/user_id come from its own body, so memory is only ever
    read or written for an identity a verified JWT resolved. `cancel` (P4-S3)
    is the turn's CancelToken: once its client has gone, nothing more runs
    and the turn raises RequestCancelled with nothing logged; it commits just
    before it logs, and from then on completes in full.

    P4-SEC F16 (acs_client.guard): the turn is one ACS session. Each
    protected effect waits for the Guardian's decision first: the user's
    query, the memory read and its injection, the search and its results,
    the model call and its answer (and any served-model change), the answer
    before delivery, every persistence write (all decided before the first
    write, so a denial leaves nothing partial) and each memory record group.
    A denial is GuardDenied (403), a decision failure GuardUnavailable (503);
    neither lets the step run, and nothing after it runs. turnEnd and
    sessionEnd come right after the commit point and before the first write:
    a refusal there still writes nothing, so a client retrying a refused turn
    never repeats a write (review finding 3), and a client gone after the
    commit can't leave a `completed` chain over nothing written (R2-2)."""
    if not authenticated:  # F10b: an issued ID, else a 400; Q17-P: room left, else a 503
        open_anonymous_turn(session_id, storage_dir)
    resolved_permitted_tools = (
        permitted_tools if permitted_tools is not None else list(DEFAULT_PERMITTED_TOOLS)
    )
    data_proxy = data_proxy_for(storage_dir, authenticated)  # P4-S5: anonymous kept apart
    data_proxy.audit_capabilities(f"text_search({query[:L_OBS_MAX_CHARS]!r})",
                                  resolved_permitted_tools)
    worker = governed_worker_client(resolved_permitted_tools, authenticated, cancel)
    with guarded_turn(tenant_id=tenant_id, user_id=user_id, hera_session_id=session_id,
                      authenticated=authenticated, permitted_tools=resolved_permitted_tools,
                      worker=worker is not None, cancel=cancel) as guard:
        steps, memory_engine, records = _guarded_hops(
            guard, guard.user_message(query[:L_OBS_MAX_CHARS]), tenant_id, session_id,
            storage_dir, user_id, resolved_permitted_tools, authenticated, cancel, worker,
            data_proxy)
    if records:  # committed: the user's own memory files, a separate lock domain
        apply_turn_records(memory_engine, tenant_id, user_id, records)
    return steps


def _guarded_hops(guard, truncated_query, tenant_id, session_id, storage_dir, user_id,
                  resolved_permitted_tools, authenticated, cancel, worker, data_proxy):
    """The turn's hops and its logging, inside the guarded session (see
    _run_pipeline_sync). Returns (steps, the memory engine or None, the
    user-memory records the Guardian allowed). Both audit records name the
    query that ran (guard.query, MODIFY applied; review finding 9)."""
    # P4-S5: SessionUserError (403) here, before the model runs or anything
    # is written, unless the caller may use this session (query_session).
    # An anonymous caller's session is its own anonymous~ file (session_owner).
    with claim_session(tenant_id, session_id, storage_dir, user_id, authenticated):
        memory_engine: Optional[UserMemoryEngine] = None
        if authenticated:  # the storage_dir note above: query_memory.turn_memory
            memory_engine, _ = guard.read_memory(
                lambda: turn_memory(storage_dir, tenant_id, user_id))

        # Both hops run before anything is logged: a failed worker call leaves
        # no half-logged turn for reconnection replay to serve as complete.
        results = guard.search(truncated_query, lambda q: _search_engine.text_search(q, top_k=5))
        truncated_query = guard.query
        if cancel is not None:
            cancel.raise_if_cancelled()  # an abandoned turn asks the worker nothing
        # No evidence, no summary: an empty retrieval asks the worker nothing.
        worker_answer = guard.worker(
            truncated_query, results, lambda q: ask_worker(worker, q, results)
        ) if worker and results else None
        # Before any SSE frame; it decides guard.memory_context too (R2-1)
        results, worker_answer = guard.respond(results, worker_answer)
        action_payload = f"text_search({truncated_query!r})"
        data_proxy.audit_capabilities(action_payload, resolved_permitted_tools)
        guard.authorize_writes(guard.writes_for(results, worker_answer))  # R2-8: needs no lock

        with (_get_session_lock(tenant_id, session_id, storage_dir, not authenticated),
              admit_anonymous_turn(authenticated, storage_dir, session_id, results, guard)):
            trajectory_logger = open_owned_session(  # re-checked; persists a new owner
                tenant_id, session_id, storage_dir, user_id, authenticated
            )
            if worker_answer is not None:  # P4-S4: before the turn logs anything
                _refuse_logged_run(trajectory_logger, worker_answer.run)
            records = guard.memory_records(*turn_record_groups(  # step_count: this step's id
                memory_engine, session_id, trajectory_logger.step_count, truncated_query,
                results)) if memory_engine is not None else []
            if cancel is not None:
                cancel.commit()  # RequestCancelled if abandoned; otherwise logged in full
            guard.finish()  # turnEnd, sessionEnd: the last Guardian exchanges, before any write
            step_id = trajectory_logger.log_step(
                observation=json.dumps(results),
                hidden_state={"hop": 0},
                action={"tool": "text_search", "args": {"query": truncated_query}},
                outcome=results,
                reward=0.0,
                metadata={"memory_context": guard.memory_context},
            )
            steps = [trajectory_logger.get_step(step_id)]

            # Must stay inside the same per-session lock as the block above —
            # both write files keyed by session_id, and releasing the lock
            # first lets concurrent same-session callers race on this
            # trajectory JSONL's shared .tmp path (Windows refuses concurrent
            # opens of the same file, unlike POSIX, so this isn't just a
            # lost-update risk here but an outright PermissionError).
            data_proxy.intercept_step(
                tenant_id=tenant_id,
                user_id=user_id,
                session_id=session_id,
                model_id="text_search_engine",
                step_number=step_id,
                observation_raw=json.dumps(results),
                hidden_thought=json.dumps({"hop": 0}),
                action_name="text_search",
                action_payload=action_payload,
                action_outcome=json.dumps(results),
                scalar_reward=0.0,
                permitted_tools=resolved_permitted_tools,
            )

            # Inside the lock too: the turn's steps stay contiguous in the
            # session file, which reconnection replay relies on.
            if worker_answer is not None:  # the query the model was asked (finding 9)
                steps.append(log_worker_step(
                    worker_answer, trajectory_logger, data_proxy, user_id=user_id,
                    query=guard.worker_query, evidence_step_id=step_id,
                    permitted_tools=resolved_permitted_tools, authenticated=authenticated,
                    committed=cancel is None or cancel.committed))
    return steps, memory_engine, records


async def stream_query_trajectory(
    query: str,
    tenant_id: str,
    session_id: str,
    storage_dir: Optional[Union[str, Path]] = None,
    user_id: str = "anonymous",
    permitted_tools: Optional[List[str]] = None,
    last_event_id: Optional[str] = None,
    authenticated: bool = False,
) -> AsyncIterator[str]:
    """Run one turn against the shared SearchEngine (and the governed
    worker, when there is one), log it via ATDP, and yield each of its
    steps framed as an SSE event. Truncates the query to L_obs=4000 before
    both the search and the logged action, per Law #7. Raises
    PermissionError (propagated from AgenticDataProxy's zero-trust
    capability gate) before yielding anything if permitted_tools doesn't
    cover this pipeline's retrieval tool — query_api's route pre-fetches
    this generator's first chunk specifically so that violation can still
    become an HTTP 403 before any SSE bytes go out. A worker failure is
    raised before anything is yielded too, the same way.

    HERA-019: when last_event_id is given AND the caller is
    authenticated, first checks whether this session already has a
    persisted step right after that cursor (see replay_persisted_turn)
    and replays it and the rest of its turn instead of running a new
    turn — SSE reconnection recovery. Also injects the caller's Active
    Memory Pyramid context before the turn and reconciles new memory
    records after it (see query_memory).

    Reconnection replay requires authenticated=True for the same reason
    _run_pipeline_sync requires it for the memory pyramid: tenant_id is
    an unverified, client-supplied string for an anonymous call, so
    replay_persisted_turn's tenant-ownership check would be trivially
    bypassable — an anonymous caller could just type a real tenant's
    tenant_id/session_id into the body and read back that tenant's
    already-logged step (including its injected memory_context) with no
    token at all. Anonymous calls therefore always run a fresh turn,
    ignoring any Last-Event-ID header.

    HERA-023-SUB-0: tenant_id and session_id become path segments of the
    session file, so both must match [A-Za-z0-9_-]{1,64}; otherwise this
    raises atdp_logger.InvalidTrajectoryId before yielding or writing
    anything (query_api turns that into HTTP 400, like the 403 above).

    P4-S5: a session belongs to the authenticated user who started it
    (session_owner). Anyone else's turn or replay raises SessionUserError,
    a PermissionError (403), before the model runs or anything is written.
    P4-SEC F10b: an anonymous turn runs as the server's anonymous identity,
    whatever its body named, outside tenants/ (atdp_paths, session_owner), and
    only under an ID HERA issued (anonymous_session.stream_session); else a 400.
    Q17-P: it needs room in anonymous_storage's quota, else AnonymousStorageFull (503)."""
    require_valid_ids(tenant_id, session_id)
    if not authenticated:
        tenant_id, user_id = ANONYMOUS_TENANT_ID, ANONYMOUS_USER_ID
    if last_event_id is not None and authenticated:  # P4-SEC F16: a guarded read and delivery
        replay_steps = await asyncio.to_thread(
            guarded_replay, session_id, tenant_id, storage_dir, last_event_id, user_id
        )
        if replay_steps:
            for step in replay_steps:
                yield _format_sse(step, step["step_id"])
            return

    # P4-S3: if this task is cancelled (sse_response, on the client's
    # disconnect), the turn's token is cancelled with it.
    cancel = CancelToken()
    steps = await run_cancellable(
        cancel,
        _run_pipeline_sync,
        query,
        tenant_id,
        session_id,
        storage_dir,
        user_id,
        permitted_tools,
        authenticated,
        cancel,
    )
    for step in steps:
        yield _format_sse(step, step["step_id"])
