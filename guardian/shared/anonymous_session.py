# component: shared_mimo_hub
# role: anonymous_session_id_issuance
# consumes: guardian/shared/atdp_paths.py
# produces: ANONYMOUS_SESSION_HEADER, ISSUED_ID_PREFIX, SESSION_FILE_CAP_BYTES,
#           UnissuedAnonymousSessionId,
#           is_issued_anonymous_id, new_anonymous_session_id, require_issued_anonymous_id,
#           resolve_anonymous_session_id, stream_session
# db_role: none

"""Server-generated anonymous session IDs (P4-SEC F10b, decision #4).

An anonymous /query/stream turn's session is identified by an ID HERA
issues: ISSUED_ID_PREFIX + secrets.token_urlsafe(32) (256 random bits, 48
characters, inside the session-ID alphabet [A-Za-z0-9_-]{1,64}). It comes
back in the response header ANONYMOUS_SESSION_HEADER, and the caller sends
it as the next request's session_id to continue that session.

resolve_anonymous_session_id is the whole rule. A requested ID continues a
session only if it is an issued ID whose anonymous session file already
exists and is under SESSION_FILE_CAP_BYTES (Q17-P). Any other valid value,
including a well-formed issued ID with no file (never written, or deleted by
anonymous_storage's retention sweep) or with a file at the cap, starts a
new session under a fresh server ID: a client can never
choose, claim or create the ID its anonymous data is stored under, and
continuing someone else's session needs their 256-bit ID. No ID at all
(absent or blank) starts a new session too: a first turn has nothing to
send. A non-empty ID that isn't a safe path segment is passed through
unchanged, so the pipeline still refuses it with a 400, as before (review #7).

The file checked is atdp_paths.session_file_path's, the one the pipeline's
writer opens, for the same storage_dir (None in production), so the check
and the write can't look in different places.

The entry layer (query_api's route, via stream_session) resolves the ID,
because only it can return a new one to the caller. The pipeline refuses an
anonymous turn under any other ID (require_issued_anonymous_id, a 400), so a
caller that skips resolution can't store anonymous data under an ID it
chose; it never issues a replacement itself.

Possession of an issued ID is what continues its session (a bearer value):
clients should keep it confidential. A continuation sent before the first
turn has been written starts a new session. Authenticated sessions keep
their client-chosen IDs; P4-S5's ownership rule protects them.
"""

import re
import secrets
import stat
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from guardian.shared.atdp_paths import (
    ANONYMOUS_TENANT_ID,
    InvalidTrajectoryId,
    is_valid_session_id,
    session_file_path,
)

ANONYMOUS_SESSION_HEADER = "X-HERA-Session-Id"
ISSUED_ID_PREFIX = "anon-"
# Q17-P (F10b R2-2): a session file this large isn't continued; its next turn
# starts a new session (anonymous_storage has the global quota and retention).
SESSION_FILE_CAP_BYTES = 1 << 20
_ISSUED_ID = re.compile(rf"{re.escape(ISSUED_ID_PREFIX)}[A-Za-z0-9_-]{{43}}")


class UnissuedAnonymousSessionId(InvalidTrajectoryId):
    """An anonymous turn reached the pipeline under an ID HERA didn't issue."""


def new_anonymous_session_id() -> str:
    return ISSUED_ID_PREFIX + secrets.token_urlsafe(32)


def is_issued_anonymous_id(session_id) -> bool:
    return isinstance(session_id, str) and _ISSUED_ID.fullmatch(session_id) is not None


def require_issued_anonymous_id(session_id) -> None:
    """UnissuedAnonymousSessionId (an InvalidTrajectoryId: HTTP 400) unless
    session_id has the issued form, i.e. it went through resolution."""
    if not is_issued_anonymous_id(session_id):
        raise UnissuedAnonymousSessionId(
            "an anonymous session_id must be one the service issued (resolve it first)"
        )


def resolve_anonymous_session_id(
    requested: Optional[str], storage_dir: Optional[Union[str, Path]] = None
) -> str:
    """The session an anonymous turn uses: requested, if it is an issued ID
    with a session file where the pipeline will write it (storage_dir as the
    pipeline gets it); requested unchanged if it is non-empty and unsafe (the
    pipeline's 400); otherwise, absent or blank included, a new issued ID."""
    if not requested:
        return new_anonymous_session_id()
    if not is_valid_session_id(requested):
        return requested
    if is_issued_anonymous_id(requested):  # before any disk access
        path = session_file_path(ANONYMOUS_TENANT_ID, requested, storage_dir, anonymous=True)
        if _continuable(path):
            return requested
    return new_anonymous_session_id()


def _continuable(path: Path) -> bool:
    """A session file that exists and is under SESSION_FILE_CAP_BYTES."""
    try:
        status = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size < SESSION_FILE_CAP_BYTES


def stream_session(
    requested: Optional[str], authenticated: bool, storage_dir: Optional[Union[str, Path]] = None
) -> Tuple[Optional[str], Dict[str, str]]:
    """/query/stream's (session_id, extra response headers): an
    authenticated caller's own ID and no header; an anonymous caller's
    resolved ID, returned in ANONYMOUS_SESSION_HEADER. storage_dir must be
    the one the pipeline is given."""
    if authenticated:
        return requested, {}
    session_id = resolve_anonymous_session_id(requested, storage_dir)
    return session_id, {ANONYMOUS_SESSION_HEADER: session_id}
