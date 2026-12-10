# component: atdp_logger
# role: data_proxy_trajectory_interceptor
# consumes: guardian/shared/
# produces: /memory/long_term/tenants/{tenant_id}/atdp_trajectories/
# db_role: event_log_writer

"""Agent Trajectory Data Protocol (ATDP) logger and data-proxy interceptor.

Converts step-level decision events into typed, auditable, replayable,
credit-assignable event sequences per Milestone 7 System Identity Law #7
(hard L_obs=4000 truncation) and Law #10 (POSIX atomic writes).

Session files live in per-tenant directories (HERA-023-SUB-0); atdp_paths
spells out that layout and the ID rules, and every name it defines is
re-exported here.

A session file is stamped with the tenant that wrote it. The logger
refuses to reopen a file stamped with another tenant
(SessionOwnershipError) rather than re-stamp it as its own, the same
ownership rule the original project's session readers (not in this repository) apply.

Phase 4 P4-S5: a session file may also carry its owner, the authenticated
user_id that started it (top-level "user_id"; absent for an unbound
session). The logger keeps it through every rewrite, re-reading it before
every write, but never decides who may use the
session; session_owner does. read_session_owner is the one owner peek.
"""

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple, Union

from guardian.shared.atdp_paths import (  # noqa: F401  (re-exported)
    ANONYMOUS_PREFIX,
    DEFAULT_LONG_TERM_DIR,
    InvalidTrajectoryId,
    is_valid_session_id,
    is_valid_tenant_id,
    require_valid_ids,
    require_valid_tenant_id,
    session_file_path,
    stamp_tenant_id,
    tenant_trajectory_dir,
)
from guardian.shared.constants import L_OBS_MAX_CHARS

logger = logging.getLogger("atdp_logger")

REWARD_MIN = -1.0
REWARD_MAX = 1.0
SHARING_RETRIES = 20
SHARING_WAIT_S = 0.005
ON_WINDOWS = os.name == "nt"  # whether to retry a sharing violation; tests patch this, not os.name


class SessionOwnershipError(PermissionError):
    """The session file is stamped with a different tenant than the caller
    (or, as session_owner.SessionUserError, may not be used by this user)."""


def _owner_of(payload: dict, tenant_id: str, session_id: str) -> Optional[str]:
    if payload.get("tenant_id") != tenant_id:
        raise SessionOwnershipError(f"session {session_id} belongs to another tenant")
    return payload.get("user_id")


def _sharing_retry(call, *args):
    """call(*args), retried briefly while Windows refuses it because another
    logger has the file open or is replacing it (a sharing violation, raised
    as PermissionError). Writers with no shared lock meet this now that each
    write re-reads the owner first (P4-S5 review round two). On POSIX a
    PermissionError is real, and is raised at once."""
    for attempt in range(SHARING_RETRIES):
        try:
            return call(*args)
        except PermissionError:
            if not ON_WINDOWS or attempt == SHARING_RETRIES - 1:
                raise
            time.sleep(SHARING_WAIT_S)


def _read_text(path: Path) -> str:
    with open(path, "r") as f:
        return f.read()  # parsed after closing: an open file blocks os.replace on Windows


def read_session_owner(path: Path, tenant_id: str, session_id: str) -> Tuple[bool, Optional[str]]:
    """P4-S5's one owner peek: (whether the session file exists, its owner
    or None), from the file's top level; no step is rebuilt.
    SessionOwnershipError for a file stamped with another tenant."""
    if not path.exists():
        return False, None
    text = _sharing_retry(_read_text, path)
    return True, _owner_of(json.loads(text), tenant_id, session_id)


def _validate_reward(reward: float) -> None:
    if reward < REWARD_MIN or reward > REWARD_MAX:
        raise ValueError(f"reward {reward} outside bounds [{REWARD_MIN}, {REWARD_MAX}]")


class ATDPStep:
    """A single ATDP step tuple e_t = <o_t, h_t, a_t, y_t, r_t, m_t>."""

    def __init__(self, observation, hidden_state, action, outcome, reward, metadata, step_id):
        if len(observation) > L_OBS_MAX_CHARS:
            logger.warning(
                "L_obs truncated from %d to %d characters", len(observation), L_OBS_MAX_CHARS
            )
            observation = observation[:L_OBS_MAX_CHARS]
        _validate_reward(reward)

        self.step_id = step_id
        self.observation = observation
        self.hidden_state = hidden_state
        self.action = action
        self.outcome = outcome
        self.reward = reward
        self.metadata = metadata

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "observation": self.observation,
            "hidden_state": self.hidden_state,
            "action": self.action,
            "outcome": self.outcome,
            "reward": self.reward,
            "metadata": self.metadata,
        }


class ATDPTrajectoryLogger:
    """Manages and persists an agent session's ATDP step sequence.

    Concurrent instances of this class writing to the same session file
    (e.g. two uncoordinated processes, or two requests not sharing a
    caller-level lock) each persist safely without corrupting the file or
    crashing — _persist_atomic uses a randomized tmp filename per write
    for exactly this reason. What this class does NOT guarantee on its
    own is that both writers' steps survive: a lost update is still
    possible if two instances race the same reload-log-persist sequence
    without a shared lock. guardian/shared/query_pipeline.py's per-session lock
    (_get_session_lock, keyed by path_lock_key) exists specifically to
    prevent that for the /query/stream endpoint; any other concurrent
    caller needs an equivalent coordination point.

    Where the file goes: storage_dir, if given, is the literal directory
    the session file lives in (a caller with its own store, or a
    test); otherwise the tenant's directory
    under long_term_dir (default: the repo's memory/long_term). Either
    way both IDs are validated first, and the directory is created on
    the first write, not here. Reopening a file stamped with another
    tenant raises SessionOwnershipError (a PermissionError).
    """

    def __init__(
        self,
        session_id: str,
        tenant_id: str,
        storage_dir: Optional[Union[str, Path]] = None,
        long_term_dir: Optional[Union[str, Path]] = None,
        anonymous: bool = False,  # P4-S5: atdp_paths.ANONYMOUS_PREFIX
    ):
        self._storage_file = session_file_path(
            tenant_id, session_id, storage_dir, long_term_dir, anonymous
        )
        self._storage_dir = self._storage_file.parent
        self.session_id = session_id
        self.tenant_id = stamp_tenant_id(tenant_id, anonymous)  # F10b: "anonymous" if anonymous
        self._lock = threading.Lock()
        self.user_id: Optional[str] = None  # P4-S5: the owner; None while unbound
        self._sequence = self._load_existing_sequence()

    def _load_existing_sequence(self) -> list:
        """Reopen an already-persisted session (e.g. a late-bound reward
        update arriving in a separate request/process from the one that
        originally logged the steps) by reconstructing ATDPStep objects
        from disk. ATDPStep's constructor kwargs match to_dict()'s keys
        exactly, so this is a direct round-trip. Fresh sessions (no file
        yet) simply start with an empty sequence, unchanged from before.

        A file stamped with another tenant (restored or copied into the
        wrong directory, or a storage_dir shared between tenants) raises
        SessionOwnershipError: appending to it and persisting would
        re-stamp that tenant's steps as this tenant's."""
        if not self._storage_file.exists():
            return []
        payload = json.loads(_sharing_retry(_read_text, self._storage_file))  # as the peek
        self.user_id = _owner_of(payload, self.tenant_id, self.session_id)
        return [ATDPStep(**step_dict) for step_dict in payload["steps"]]

    def _keep_persisted_owner(self) -> None:
        """P4-S5 (review #3): a rewrite never drops or replaces an owner
        already on disk, e.g. from a cached logger opened before the session
        had one. Re-reads the owner before every write
        (review round two, #5: no timestamp shortcut), and before the write
        changes this logger's state (#3); adopts it if this logger has none,
        and refuses (SessionOwnershipError) if it names another user. Every
        caller of _persist_atomic calls this first."""
        _, owner = read_session_owner(self._storage_file, self.tenant_id, self.session_id)
        if owner is None or owner == self.user_id:
            return
        if self.user_id is not None:
            raise SessionOwnershipError(f"session {self.session_id} belongs to another user")
        self.user_id = owner

    def log_step(self, observation, hidden_state, action, outcome, reward, metadata) -> int:
        with self._lock:
            self._keep_persisted_owner()  # before the step joins the sequence
            step_metadata = dict(metadata)
            step_metadata["session_id"] = self.session_id
            step_metadata["tenant_id"] = self.tenant_id
            step_id = len(self._sequence)
            step = ATDPStep(
                observation=observation,
                hidden_state=hidden_state,
                action=action,
                outcome=outcome,
                reward=reward,
                metadata=step_metadata,
                step_id=step_id,
            )
            self._sequence.append(step)
            self._persist_atomic()
            return step_id

    @property
    def storage_file(self) -> Path:
        return self._storage_file

    def get_step(self, step_id: int) -> dict:
        """Return the persisted-shape dict for a previously logged step."""
        with self._lock:
            return self._sequence[step_id].to_dict()

    @property
    def step_count(self) -> int:
        """Total steps persisted for this session so far (including any
        reloaded from disk by _load_existing_sequence) — HERA-019's SSE
        Last-Event-ID reconnection recovery uses this to tell whether a
        step after the client's cursor already exists to replay."""
        with self._lock:
            return len(self._sequence)

    def metadata_values(self, key: str) -> list:
        """Each step's metadata[key] (None if absent), without copying a step."""
        with self._lock:
            return [step.metadata.get(key) for step in self._sequence]

    def update_late_bound_reward(
        self, step_id: int, new_reward: float, critique: Optional[str] = None
    ) -> bool:
        with self._lock:
            if step_id < 0 or step_id >= len(self._sequence):
                return False
            _validate_reward(new_reward)
            self._keep_persisted_owner()  # before the reward changes
            step = self._sequence[step_id]
            step.reward = new_reward
            if critique is not None:
                step.metadata["late_bound_critique"] = critique
            self._persist_atomic()
            return True

    def _persist_atomic(self) -> None:
        payload = {
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            **({"user_id": self.user_id} if self.user_id is not None else {}),
            "step_count": len(self._sequence),
            "steps": [s.to_dict() for s in self._sequence],
        }
        # A randomized-per-write tmp filename (not a fixed one derived
        # from _storage_file) so a second concurrent ATDPTrajectoryLogger
        # instance for the same session can never race this one's
        # os.replace() into deleting a tmp file it's still writing —
        # the same reasoning guardian/shared/wiki_writer.py's atomic_write
        # documents for its own tmp naming.
        tmp_file = self._storage_file.parent / f"{self._storage_file.name}.{uuid.uuid4().hex}.tmp"
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(tmp_file, "w") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            _sharing_retry(os.replace, str(tmp_file), str(self._storage_file))
        except Exception:
            if tmp_file.exists():
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
            raise
