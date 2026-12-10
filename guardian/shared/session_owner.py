# component: shared_mimo_hub
# role: query_session_user_ownership
# consumes: guardian/shared/atdp_logger.py
# produces: SessionUserError, check_session_user, AnonymousDataProxy, anonymous_records_dir_for,
#           data_proxy_for, open_owned_session
# db_role: posix_atomic_file_backed

"""Phase 4 P4-S5: who may use a query session (S5-D1 to S5-D9).

A session is owned by exactly one authenticated user within one tenant:
(tenant_id, session_id, user_id). The tenant comes from the session file's
directory and stamp (ATDPTrajectoryLogger refuses another tenant's file
with SessionOwnershipError, as before). The user is the session file's
top-level "user_id", set from the authenticated caller (the JWT's sub) by
the session's first write and kept through every rewrite.

check_session_user is the whole rule:
- an authenticated caller may start a session that doesn't exist yet
  (and becomes its owner), or use one it owns;
- one owned by another user is refused (owned_by_another_user);
- one that exists without an owner (from before P4-S5, or written by an
  anonymous caller) is refused (unbound_session): it is never claimed by
  whoever comes first, and there is no migration;
- an authenticated caller with no user ID is refused (no_authenticated_user);
- an anonymous caller (the Milestone 17 contract: its tenant and user are
  whatever its body says) never owns a session, and may not use an owned
  one (anonymous_caller).

Anonymous sessions live in their own namespace (review #2 and round two,
#2): the file anonymous~{session_id}.json (atdp_paths.ANONYMOUS_PREFIX),
which no authenticated session can name. An unauthenticated body can
therefore never create, or append to, a session in the authenticated
namespace, so it can't lock a user out of a session_id with an unbound file
(S5-D4 forbids claiming one). Its data-proxy records are separated too
(data_proxy_for; review round two, #1).

P4-SEC F10b: both live outside tenants/, in one server-controlled anonymous
root whose paths contain no tenant or user ID:
{long_term}/anonymous/sessions/ (atdp_paths.anonymous_trajectory_dir)
and {long_term}/anonymous/trajectories/ (atdp_paths.anonymous_records_dir,
used by AnonymousDataProxy). An anonymous turn therefore never creates or
writes a tenant directory, so it can't populate a tenant a registration is
claiming, and tenant readers never see it. Both are stamped with the
server's anonymous identity whatever the caller passed (review #1, #2), and
the owner peeks check that stamp (atdp_paths.stamp_tenant_id). Within its
own namespace the Milestone 17 behaviour is unchanged.

Each refusal is a SessionUserError, a SessionOwnershipError (so a
PermissionError: HTTP 403 on /query/stream), and carries its reason.
query_session applies the rule before a turn runs anything
(claim_session), before a replay, and again when the turn writes
(open_owned_session).
"""

from pathlib import Path
from typing import Optional, Union

from guardian.shared.atdp_logger import (
    ATDPTrajectoryLogger,
    InvalidTrajectoryId,
    SessionOwnershipError,
    is_valid_session_id,
    read_session_owner,
    session_file_path,
    stamp_tenant_id,
)
from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID, ANONYMOUS_USER_ID, anonymous_records_dir
from guardian.shared.data_proxy import AgenticDataProxy

OWNED_BY_ANOTHER_USER = "owned_by_another_user"
UNBOUND_SESSION = "unbound_session"
NO_AUTHENTICATED_USER = "no_authenticated_user"
ANONYMOUS_CALLER = "anonymous_caller"


class SessionUserError(SessionOwnershipError):
    """The caller may not use this session; reason says why."""

    def __init__(self, session_id: str, reason: str):
        super().__init__(f"session {session_id} refused: {reason}")
        self.reason = reason


def check_session_user(
    session_id: str,
    owner: Optional[str],
    exists: bool,
    user_id: Optional[str],
    authenticated: bool,
) -> None:
    """SessionUserError unless the caller (user_id, authenticated) may use
    the session whose file exists (or not) with owner (None: unbound)."""
    if not authenticated:
        if owner is not None:
            raise SessionUserError(session_id, ANONYMOUS_CALLER)
        return
    if not isinstance(user_id, str) or not user_id:
        raise SessionUserError(session_id, NO_AUTHENTICATED_USER)
    if not exists:
        return
    if owner is None:
        raise SessionUserError(session_id, UNBOUND_SESSION)
    if owner != user_id:
        raise SessionUserError(session_id, OWNED_BY_ANOTHER_USER)


def anonymous_records_dir_for(workspace_root: Optional[Union[str, Path]]) -> Path:
    """The directory AnonymousDataProxy(workspace_root=...) writes to (the
    pipeline's storage_dir is that root); anonymous_storage counts it (Q17)."""
    root = None if workspace_root is None else Path(workspace_root)
    return anonymous_records_dir(None if root is None else root / "memory" / "long_term")


class AnonymousDataProxy(AgenticDataProxy):
    """The data proxy for an anonymous turn: its records go under
    atdp_paths.anonymous_records_dir (by default beside the anonymous
    session files; under {root}/memory/long_term for a workspace root),
    never under tenants/ (F10b). Neither the tenant nor the user is a path
    segment, and every record is stamped with the server's anonymous
    identity, whatever its caller passed (review #2)."""

    def __init__(self, redis_client=None, workspace_root: Optional[Path] = None):
        super().__init__(redis_client=redis_client, workspace_root=workspace_root)
        self._records_dir = anonymous_records_dir_for(workspace_root)

    def intercept_step(self, tenant_id: str, user_id: str, *args, **kwargs) -> dict:
        return super().intercept_step(ANONYMOUS_TENANT_ID, ANONYMOUS_USER_ID, *args, **kwargs)

    def _trajectory_path(self, tenant_id: str, user_id: str, session_id: str) -> Path:
        if not is_valid_session_id(session_id):
            raise InvalidTrajectoryId("session_id is not a safe path segment")
        return self._records_dir / f"trajectory_{session_id}.jsonl"


def data_proxy_for(
    storage_dir: Optional[Union[str, Path]], authenticated: bool
) -> AgenticDataProxy:
    """The turn's data proxy (workspace root storage_dir, as before)."""
    proxy_class = AgenticDataProxy if authenticated else AnonymousDataProxy
    return proxy_class(workspace_root=storage_dir)


def open_owned_session(
    tenant_id: str,
    session_id: str,
    storage_dir: Optional[Union[str, Path]],
    user_id: Optional[str],
    authenticated: bool,
) -> ATDPTrajectoryLogger:
    """The session's logger, once the caller may use it: an anonymous
    caller's is the anonymous~ file. The caller holds the session lock. The rule is
    checked on the owner peek (read_session_owner) before the logger loads
    the steps. An authenticated caller's new session gets the caller as its
    owner, persisted by the logger's next (the turn's first) write.
    SessionOwnershipError for another tenant's file; SessionUserError per
    check_session_user. Writes nothing."""
    anonymous = not authenticated
    path = session_file_path(tenant_id, session_id, storage_dir, anonymous=anonymous)
    exists, owner = read_session_owner(path, stamp_tenant_id(tenant_id, anonymous), session_id)
    check_session_user(session_id, owner, exists, user_id, authenticated)
    trajectory_logger = ATDPTrajectoryLogger(
        session_id=session_id, tenant_id=tenant_id, storage_dir=storage_dir, anonymous=anonymous
    )
    if authenticated and not exists:
        if trajectory_logger.storage_file.exists():  # started elsewhere since the peek
            check_session_user(session_id, trajectory_logger.user_id, True, user_id, True)
        trajectory_logger.user_id = user_id
    return trajectory_logger
