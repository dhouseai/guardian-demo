# component: shared_mimo_hub
# role: gpu_lease_acquisition
# consumes: guardian/shared/hardware_reservations.py, guardian/shared/gpu_lease.py,
#           guardian/shared/vram_scheduler.py
# produces: acquire_gpu_lease, hardware_vram_lock
# db_role: none

"""Acquiring a HardwareScheduler reservation as a renewable GpuLease
(HERA-024-SUB-6A; split out of hardware_scheduler.py, which re-exports
both). A confirmed reservation is valid exactly as long as its lock key
exists, so renew_vram_lock only extends the key's lease, and the GpuLease
heartbeat keeps it renewed for the whole hold, up to the R3 maximum hold
(see gpu_lease)."""

from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Optional

from guardian.shared.gpu_lease import REQUEST_MAX_HOLD_S, GpuLease
from guardian.shared.hardware_reservations import TIER_EXCLUSIVE
from guardian.shared.vram_scheduler import DEFAULT_LOCK_TIMEOUT_MS, VramLockBusy

if TYPE_CHECKING:  # hardware_scheduler imports this module
    from guardian.shared.hardware_scheduler import HardwareScheduler


def acquire_gpu_lease(
    scheduler: "HardwareScheduler",
    component_name: str,
    required_vram_mb: int,
    tier: str = TIER_EXCLUSIVE,
    lease_ms: int = DEFAULT_LOCK_TIMEOUT_MS,
    heartbeat: bool = True,
    max_hold_s: Optional[float] = REQUEST_MAX_HOLD_S,
) -> GpuLease:
    """Acquires the lock and starts its heartbeat (HERA-024-SUB-6A). The
    caller must call release() on the returned lease. VramLockBusy when the
    lock is refused. If the heartbeat can't start, the lock is released
    before the error propagates, so it never outlives a failed start.
    max_hold_s defaults to the R3 request limit; pass None only for a hold
    that ends on its own terms (SUB-6B's resident reservations)."""
    lease = GpuLease(scheduler, component_name, lease_ms, max_hold_s)
    if not scheduler.acquire_vram_lock(
        component_name, required_vram_mb=required_vram_mb, tier=tier, lease_ms=lease_ms
    ):
        raise VramLockBusy(f"HardwareScheduler could not acquire lock for {component_name!r}")
    if heartbeat:
        try:
            lease.start()
        except BaseException:
            scheduler.release_vram_lock(component_name)
            raise
    return lease


@contextmanager
def hardware_vram_lock(
    scheduler: "HardwareScheduler",
    component_name: str,
    required_vram_mb: int,
    tier: str = TIER_EXCLUSIVE,
    lease_ms: int = DEFAULT_LOCK_TIMEOUT_MS,
    heartbeat: bool = True,
    max_hold_s: Optional[float] = REQUEST_MAX_HOLD_S,
) -> Iterator[GpuLease]:
    """`with`-block adapter over HardwareScheduler's acquire/release pair
    (HardwareScheduler itself isn't a context manager — one instance can
    hold several distinct component_name locks at once, unlike
    VramScheduler's one-lock-per-instance shape). Raises VramLockBusy on
    a failed acquisition (reused, not a new exception type) so every
    HERA-REM-001-SUB-2 call site's existing `except VramLockBusy:`
    degrade-to-no-op handling keeps working unchanged after switching
    from a raw VramScheduler to this centralized scheduler.

    Yields the GpuLease (HERA-024-SUB-6A). With heartbeat on (the default,
    R5) the lease is renewed every lease_ms / 3 until the block exits or
    max_hold_s passes (by default the R3 request limit, 15 minutes). A lost
    lease doesn't interrupt the block: check lease.lease_lost after it (R4)."""
    lease = acquire_gpu_lease(
        scheduler, component_name, required_vram_mb, tier, lease_ms, heartbeat, max_hold_s
    )
    try:
        yield lease
    finally:
        lease.release()
