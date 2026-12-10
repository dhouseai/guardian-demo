# component: atdp_logger
# role: atdp_session_ids_and_paths
# consumes: guardian/shared/constants.py
# produces: DEFAULT_LONG_TERM_DIR, ANONYMOUS_PREFIX, ANONYMOUS_DIRNAME, ANONYMOUS_TENANT_ID,
#           ANONYMOUS_USER_ID, InvalidTrajectoryId, is_valid_tenant_id, is_valid_session_id,
#           require_valid_tenant_id, require_valid_ids, tenant_trajectory_dir,
#           anonymous_trajectory_dir, anonymous_records_dir, stamp_tenant_id, session_file_path
# db_role: none

"""Where ATDP session files live, and which IDs may name them (split out of
atdp_logger.py, which re-exports the names from before F10b).

Session files live in per-tenant directories (HERA-023-SUB-0):
memory/long_term/tenants/{tenant_id}/atdp_trajectories/{session_id}.json.
tenant_trajectory_dir() is the one place that layout is spelled out;
readers call it rather than rebuilding the path. Both IDs become path segments, so both must
match [A-Za-z0-9_-]{1,64} (constants.TENANT_ID_PATTERN /
SESSION_ID_PATTERN) — otherwise "../other-tenant/..." could write outside
the tenant's directory — and neither may be a Windows device name such as
NUL (constants.WINDOWS_RESERVED_NAMES).

Phase 4 P4-S5 (review round two, #2): an anonymous caller's session file is
{ANONYMOUS_PREFIX}{session_id}.json. "~" is outside the session-ID alphabet,
so no authenticated session can ever name that file.

P4-SEC F10b: by default it lives in {long_term_dir}/anonymous/sessions,
outside tenants/ (anonymous_trajectory_dir). Its path never contains a
tenant_id: an unauthenticated body names whatever tenant it likes, so a
tenant-keyed anonymous path let it create, or populate, any tenant's
directory, including one a registration was about to claim. Tenant readers
never list it. The anonymous identity is the server's own
(ANONYMOUS_TENANT_ID, ANONYMOUS_USER_ID), never the body's: query_pipeline
sets it for the turn, and (review #1, #2) every anonymous writer stamps it
whatever its caller passed (stamp_tenant_id; AnonymousDataProxy). Its data-
proxy records live in anonymous_records_dir. The tenant ID "anonymous" can't
be registered (tenant_registration.RESERVED_TENANT_KEYS).
"""

from pathlib import Path
from typing import Optional, Union

from guardian.shared.constants import (
    ID_SEGMENT_REGEX,
    SESSION_ID_PATTERN,
    TENANT_ID_PATTERN,
    WINDOWS_RESERVED_NAMES,
)

DEFAULT_LONG_TERM_DIR = Path(__file__).resolve().parents[2] / "memory" / "long_term"
ANONYMOUS_PREFIX = "anonymous~"
ANONYMOUS_DIRNAME = "anonymous"  # {long_term_dir}/anonymous, a sibling of tenants/
ANONYMOUS_TENANT_ID = "anonymous"  # the stamp in anonymous files; never a path segment
ANONYMOUS_USER_ID = "anonymous"


class InvalidTrajectoryId(ValueError):
    """A tenant_id or session_id that isn't a safe path segment."""


def _is_safe_segment(value, pattern) -> bool:
    return (
        isinstance(value, str)
        and pattern.fullmatch(value) is not None
        and value.upper() not in WINDOWS_RESERVED_NAMES
    )


def is_valid_tenant_id(tenant_id) -> bool:
    return _is_safe_segment(tenant_id, TENANT_ID_PATTERN)


def is_valid_session_id(session_id) -> bool:
    return _is_safe_segment(session_id, SESSION_ID_PATTERN)


def require_valid_tenant_id(tenant_id) -> None:
    """InvalidTrajectoryId (a ValueError) unless tenant_id is a safe path
    segment."""
    if not is_valid_tenant_id(tenant_id):
        raise InvalidTrajectoryId(
            f"tenant_id must match {ID_SEGMENT_REGEX} and not be a reserved device name"
        )


def require_valid_ids(tenant_id, session_id) -> None:
    """InvalidTrajectoryId (a ValueError) unless both IDs are safe path
    segments."""
    require_valid_tenant_id(tenant_id)
    if not is_valid_session_id(session_id):
        raise InvalidTrajectoryId(
            f"session_id must match {ID_SEGMENT_REGEX} and not be a reserved device name"
        )


def tenant_trajectory_dir(tenant_id: str, long_term_dir: Optional[Union[str, Path]] = None) -> Path:
    """{long_term_dir}/tenants/{tenant_id}/atdp_trajectories — the
    directory holding tenant_id's session files. InvalidTrajectoryId for an unsafe
    tenant_id. long_term_dir defaults to the repo's memory/long_term."""
    require_valid_tenant_id(tenant_id)
    return _root(long_term_dir) / "tenants" / tenant_id / "atdp_trajectories"


def anonymous_trajectory_dir(long_term_dir: Optional[Union[str, Path]] = None) -> Path:
    """{long_term_dir}/anonymous/sessions — every anonymous
    session file, whichever tenant its request named (F10b)."""
    return _root(long_term_dir) / ANONYMOUS_DIRNAME / "sessions"


def anonymous_records_dir(long_term_dir: Optional[Union[str, Path]] = None) -> Path:
    """{long_term_dir}/anonymous/trajectories — every anonymous turn's
    data-proxy records (session_owner.AnonymousDataProxy; F10b review #5)."""
    return _root(long_term_dir) / ANONYMOUS_DIRNAME / "trajectories"


def stamp_tenant_id(tenant_id: str, anonymous: bool) -> str:
    """The tenant an ATDP session file is stamped with and checked against:
    an anonymous file's is always ANONYMOUS_TENANT_ID, whatever its caller
    passed (F10b review #1)."""
    return ANONYMOUS_TENANT_ID if anonymous else tenant_id


def _root(long_term_dir: Optional[Union[str, Path]]) -> Path:
    return Path(long_term_dir) if long_term_dir is not None else DEFAULT_LONG_TERM_DIR


def session_file_path(
    tenant_id: str,
    session_id: str,
    storage_dir: Optional[Union[str, Path]] = None,
    long_term_dir: Optional[Union[str, Path]] = None,
    anonymous: bool = False,
) -> Path:
    """The file ATDPTrajectoryLogger(session_id, tenant_id, storage_dir,
    long_term_dir, anonymous) reads and writes. InvalidTrajectoryId for
    unsafe IDs. An anonymous file's default directory ignores tenant_id
    (F10b); storage_dir, a server-side override, is used as given."""
    require_valid_ids(tenant_id, session_id)
    if storage_dir is not None:
        directory = Path(storage_dir)
    elif anonymous:
        directory = anonymous_trajectory_dir(long_term_dir)
    else:
        directory = tenant_trajectory_dir(tenant_id, long_term_dir)
    return directory / f"{ANONYMOUS_PREFIX if anonymous else ''}{session_id}.json"
