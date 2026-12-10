# component: acs_guardian
# role: acs_guardian_session_table_and_replay_state
# consumes: none
# produces: Session, SessionTable
# db_role: none

"""Established ACS sessions and their replay state (F16-T03; C-38).

A session exists only after a successful handshake/hello, keyed by the
lowercase form of its session_id (T02 `uuid_key`). Each session keeps the
request_ids it has accepted, also lowercase, so case variants of one UUID are
one request (T02 spec §6). Replay state is per session: the same request_id
in two sessions is two requests, and one session's traffic can't reject or
admit another's.

`admit` is a hook's whole session step under one lock (review finding 10):
the session exists, the method was declared, the version is the negotiated
one, and the request_id is new, which it then records. So two concurrent
copies of a request can't both pass. Every failure refuses:
- no session: `capability.no_session` (-32003);
- a method the client didn't declare: `capability.not_negotiated` (-32003).
  A declared method the Guardian doesn't evaluate is admitted: the pinned
  ServerHello says "Clients MAY still emit them for audit but MUST treat them
  as ALLOW-by-default" (handshake.json:80; review finding 1, declined);
- another acs_version: `params.acs_version_mismatch` (-32602, review finding
  5). §17.1 keeps -32001 for the handshake, and its recovery (re-handshake)
  can't work mid-session;
- a duplicate: `replay.duplicate_request_id` (-32005);
- a full session: `internal.replay_capacity` (-32603, never a silent forget).

`max_sessions` bounds the table (review finding 3): a handshake past it is
`session.capacity` (-32000). Nothing is evicted or expired. In memory only:
persistence, restart semantics, tenant partitioning (U-4), and ending a
session at sessionEnd are T04's (AD-4)."""

import threading
from dataclasses import dataclass, field

from guardian.shared.acs.errors import AcsError


@dataclass(frozen=True)
class Session:
    """What the handshake negotiated. Read-only; the table owns replay state."""

    session_id: str
    negotiated_version: str
    methods_implemented: frozenset
    methods_evaluated: tuple


@dataclass
class _Entry:
    session: Session
    seen: set = field(default_factory=set)


class SessionTable:
    def __init__(self, *, max_requests_per_session: int, max_sessions: int):
        self._max_requests = max_requests_per_session
        self._max_sessions = max_sessions
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.Lock()

    def ensure_new(self, session_id: str, request_id: str) -> None:
        """Refuse a handshake for a session that exists: a repeat of its
        handshake is a replay, any other is refused (renegotiation is
        undefined in v0.1, spec.md:77)."""
        with self._lock:
            self._refuse_existing(session_id, request_id)

    def establish(self, session: Session, request_id: str) -> None:
        """Create the session with the handshake's request_id recorded. It
        re-checks under the lock, so of two concurrent handshakes one wins."""
        with self._lock:
            self._refuse_existing(session.session_id, request_id)
            if len(self._entries) >= self._max_sessions:
                raise AcsError("session.capacity")
            self._entries[session.session_id] = _Entry(session, {request_id})

    def admit(self, session_id: str, request_id: str, *, method: str,
              acs_version: str) -> Session:
        """Admit one hook request, recording its request_id; see the module notes."""
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is None:
                raise AcsError("capability.no_session")
            if method not in entry.session.methods_implemented:
                raise AcsError("capability.not_negotiated")
            if acs_version != entry.session.negotiated_version:
                raise AcsError("params.acs_version_mismatch")
            if request_id in entry.seen:
                raise AcsError("replay.duplicate_request_id")
            if len(entry.seen) >= self._max_requests:
                raise AcsError("internal.replay_capacity")
            entry.seen.add(request_id)
            return entry.session

    def end(self, session_id: str) -> None:
        """Forget a session and its replay state (F16-T04: sessionEnd sealed
        it, or it idled out). Its later hooks are `capability.no_session`. A
        new handshake under the same session_id passes this table. In the
        same tenant the chain store refuses a second row for it (`internal.
        session_setup_failed`). The store is one file per tenant, so another
        tenant's handshake under that session_id (only a key holder can sign
        one; HERA's client uses a fresh uuid4) is a new session (R2-7): its
        own row, empty chain and replay state. The ended session's row stays
        closed with its chain unchanged, and its signed hooks carry their
        tenant_id, so the new session refuses them (`session.tenant_mismatch`).
        So an ended session can't be reopened or replayed into."""
        with self._lock:
            self._entries.pop(session_id, None)

    def _refuse_existing(self, session_id: str, request_id: str) -> None:
        entry = self._entries.get(session_id)
        if entry is not None:
            if request_id in entry.seen:
                raise AcsError("replay.duplicate_request_id")
            raise AcsError("session.already_established")
