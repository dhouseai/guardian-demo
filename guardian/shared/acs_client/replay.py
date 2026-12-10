# component: shared_acs_client
# role: acs_client_guarded_reconnection_replay
# consumes: guardian/shared/acs_client/guard.py, guardian/shared/query_session.py
# produces: guarded_replay
# db_role: posix_atomic_file_backed (reads only)

"""SSE reconnection replay through the Guardian (F16-T09; no unguarded
alternate path). HERA-019's replay re-delivers a persisted turn from the
session store: a protected read and a delivery, so it is its own ACS
session (AD-5: one per HERA request that does guarded work): toolCallRequest
`atdp_trajectory` read (the cursor a control argument), the read itself
(`replay_persisted_turn`, which still applies HERA's own ownership check,
P4-S5), toolCallResult, and agentResponse before anything is yielded. A
denial or decision failure delivers nothing. Only authenticated callers
replay (query_pipeline).

The session itself is `guard.replay_turn`, which the step-gate plug-in's
replay also runs (S2-04a, RP-1 to RP-4); this path has no E-2 conversion,
so today's caller keeps today's behaviour until S2-11 (CT-55)."""

from guardian.shared.acs_client.guard import replay_turn
from guardian.shared.query_session import replay_persisted_turn


def guarded_replay(session_id: str, tenant_id: str, storage_dir, last_event_id: str,
                   user_id: str) -> list:
    return replay_turn(tenant_id=tenant_id, user_id=user_id, hera_session_id=session_id,
                       cursor=last_event_id, read=lambda cursor: replay_persisted_turn(
                           session_id, tenant_id, storage_dir, cursor, user_id))
