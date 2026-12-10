# component: shared_mimo_hub
# role: vram_mutex_scheduler
# consumes: redis
# produces: VramScheduler, VramLockBusy, VramSafetyBufferExceeded
# db_role: none

"""VRAM mutex scheduler backed by Redis Lua scripting."""

import logging
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)

VRAM_CEILING_GB = 12.0
VRAM_SAFETY_BUFFER_GB = 2.0
DEFAULT_LOCK_TIMEOUT_MS = 30_000

_RELEASE_SCRIPT = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""

# Extends the lease only while the caller still owns the key, so a renewal
# can never keep alive a lock that has passed to another owner. A pinned key
# (no expiry: a model host resident) stays
# pinned; renewing it only confirms ownership.
_RENEW_SCRIPT = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    if redis.call("PTTL", KEYS[1]) == -1 then
        return 1
    end
    return redis.call("PEXPIRE", KEYS[1], ARGV[2])
else
    return 0
end
"""

# Confirms ownership and changes nothing: a fit check's bound key has an
# absolute expiry (P4-S2-FC) that a renewal
# must never move later.
_CONFIRM_SCRIPT = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return 1
else
    return 0
end
"""


class VramLockBusy(Exception):
    """Raised when a component's VRAM lock is already held by another owner."""


class VramSafetyBufferExceeded(Exception):
    """Raised when granting a lock would breach the mandatory 2GB safety buffer."""


def require_within_safety_buffer(
    component_name: str, required_vram_gb: float, usable_gb: Optional[float] = None
) -> None:
    """VramSafetyBufferExceeded if required_vram_gb exceeds the usable VRAM:
    usable_gb when given (the machine's published budget, HERA-024-SUB-5-BUG-1
    D15), else the ceiling minus the mandatory safety buffer. The one place
    this rule and its message live; VramScheduler and llm_client both use it."""
    if usable_gb is not None:
        if required_vram_gb > usable_gb:
            raise VramSafetyBufferExceeded(
                f"{component_name} requested {required_vram_gb}GB, "
                f"over this machine's usable {usable_gb}GB."
            )
        return
    if required_vram_gb > (VRAM_CEILING_GB - VRAM_SAFETY_BUFFER_GB):
        raise VramSafetyBufferExceeded(
            f"{component_name} requested {required_vram_gb}GB, "
            f"which breaches the mandatory {VRAM_SAFETY_BUFFER_GB}GB safety "
            f"buffer against the {VRAM_CEILING_GB}GB ceiling."
        )


class VramScheduler:
    """Redis-backed mutex guarding exclusive access to a shared GPU resource.

    `component_name` must identify the physical resource being locked (e.g.
    "rtx5070ti_gpu0"), not the calling service — every caller contending for
    the same GPU must pass the same component_name for mutual exclusion to
    actually take effect between them.

    Redis errors (e.g. a dropped connection) are deliberately left
    unhandled and propagate to the caller rather than being swallowed into
    a default return value: silently treating a broken safety mutex as
    "lock acquired" risks the GPU OOM this class exists to prevent.
    """

    def __init__(
        self,
        redis_client: Any,
        component_name: str,
        required_vram_gb: float = 2.0,
        timeout_ms: int = DEFAULT_LOCK_TIMEOUT_MS,
        owner_id: Optional[str] = None,
        usable_gb: Optional[float] = None,
    ):
        """usable_gb overrides the fixed 10 GB per-request limit (see
        require_within_safety_buffer)."""
        if required_vram_gb <= 0:
            raise ValueError(f"required_vram_gb must be positive, got {required_vram_gb}")
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {timeout_ms}")

        self.redis = redis_client
        self.component_name = component_name
        self.required_vram_gb = required_vram_gb
        self.timeout_ms = timeout_ms
        self.owner_id = owner_id or str(uuid.uuid4())
        self.usable_gb = usable_gb
        self._lock_key = f"vram_lock:{component_name}"
        self._acquired = False

    def _check_safety_buffer(self) -> None:
        require_within_safety_buffer(self.component_name, self.required_vram_gb, self.usable_gb)

    def acquire(self) -> bool:
        self._check_safety_buffer()
        acquired = self.redis.set(self._lock_key, self.owner_id, nx=True, px=self.timeout_ms)
        self._acquired = bool(acquired)
        if self._acquired:
            logger.debug(
                "%s acquired VRAM lock '%s' (%.1fGB, owner=%s)",
                self.component_name,
                self._lock_key,
                self.required_vram_gb,
                self.owner_id,
            )
        else:
            logger.debug(
                "%s could not acquire VRAM lock '%s' — already held",
                self.component_name,
                self._lock_key,
            )
        return self._acquired

    def release(self) -> bool:
        if not self._acquired:
            return False
        result = self.redis.eval(_RELEASE_SCRIPT, 1, self._lock_key, self.owner_id)
        self._acquired = False
        released = bool(result)
        if released:
            logger.debug("%s released VRAM lock '%s'", self.component_name, self._lock_key)
        else:
            logger.warning(
                "%s tried to release VRAM lock '%s' but no longer owns it "
                "(likely expired and re-acquired by another owner)",
                self.component_name,
                self._lock_key,
            )
        return released

    def renew(self) -> bool:
        """Resets this owner's lease to a full timeout_ms (HERA-024-SUB-6A).
        False, changing nothing, if the lock was never acquired or has
        expired or passed to another owner: the lease is then lost."""
        if not self._acquired:
            return False
        result = self.redis.eval(_RENEW_SCRIPT, 1, self._lock_key, self.owner_id, self.timeout_ms)
        return bool(result)

    def confirm(self) -> bool:
        """Whether this owner still holds the lock, leaving its expiry
        untouched (P4-S2-FC). False if it was never acquired, or has expired
        or passed to another owner."""
        if not self._acquired:
            return False
        return bool(self.redis.eval(_CONFIRM_SCRIPT, 1, self._lock_key, self.owner_id))

    def __enter__(self):
        if not self.acquire():
            raise VramLockBusy(f"VRAM lock for '{self.component_name}' is already held.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False
