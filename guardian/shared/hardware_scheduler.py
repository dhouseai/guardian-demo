# component: shared_mimo_hub
# role: vram_hardware_safety_scheduler
# consumes: guardian/shared/vram_scheduler.py, guardian/shared/constants.py,
#           guardian/shared/hardware_reservations.py, guardian/shared/hardware_scheduler_queries.py,
#           guardian/shared/hardware_leases.py
# produces: HardwareScheduler
# db_role: read_only

"""Substrate hardware safety scheduler for the RTX 5070 Ti (12GB VRAM), per
HERA_V2_CORE_LAWS.md Section 3 ("Advanced VRAM & Hardware Guardrails") and
the HERA-008 implementation plan's Q4 resolution (HERA-008-SUB-2).

A THIN TIERING LAYER over guardian/shared/vram_scheduler.py's VramScheduler (the
per-request safety-buffer check, `SET NX PX` locking and the Lua
compare-and-delete release), not a reimplementation: every acquisition is a
real, safety-buffer-checked VramScheduler lock underneath.

Tiered GPU Scheduling (HERA_V2_CORE_LAWS.md):
  - Tier 1 (exclusive): models >= 14B and full PKC reasoning. Locks the
    single shared physical GPU resource (constants.LOCAL_GPU_RESOURCE_NAME).
  - Tier 2 (shared): smaller backbones. Each component gets its own
    VramScheduler lock keyed by component_name.
Physical Law #4 (the Sequential Evacuation Rule and the cumulative budget)
is enforced by the reservation record and its Lua scripts
(hardware_reservations).

Reconciliation: before each check, an entry whose lock key has expired
(its owner crashed without releasing) is dropped, so an ordinary holder's
crash only transiently over-counts the budget. A model host resident is
the deliberate exception (P4-S2 problem 1, the model host's server half): its
lock key is pinned, without expiry, so a dead host's orphaned llama-server
stays counted until the host's next start has terminated or confirmed gone
its processes and released the reservation. If that host never starts
again, the capacity stays reserved: a host restart is the only recovery
path (the user's decision, P4-S2 review #2), since a finite TTL would
reopen the window in which the orphan's VRAM looked free.

HERA-024-SUB-5-BUG-1-SUB-3 (decision D15): the cumulative budget, and the
per-request limit, are the per-machine budget the model host publishes in
Redis (vram_budget), read on each reservation; USABLE_MB applies only when
none is published.

Split for the 300-line rule (2026-10-07): the record and scripts are in
hardware_reservations, the read-only and maintenance operations in
hardware_scheduler_queries, and the lease helpers in hardware_leases. Every
name this module exported before is still importable from here.
"""

import uuid
from typing import Optional

from guardian.shared.constants import LOCAL_GPU_RESOURCE_NAME
from guardian.shared.hardware_leases import acquire_gpu_lease, hardware_vram_lock
from guardian.shared.hardware_reservations import (
    _CONFIRM_RESERVATION_SCRIPT,
    _RELEASE_RESERVATION_SCRIPT,
    _RESERVATIONS_KEY,
    _RESERVE_SCRIPT,
    MB_PER_GB,
    PENDING_GRACE_MS,
    SUPPORTED_TIERS,
    TIER_EXCLUSIVE,
    TIER_SHARED,
    USABLE_MB,
    _decode,
    _parse_reservation,
    _usable_from,
)
from guardian.shared.hardware_scheduler_queries import HardwareSchedulerQueries
from guardian.shared.vram_budget import published_usable_mb
from guardian.shared.vram_scheduler import (
    DEFAULT_LOCK_TIMEOUT_MS,
    VramSafetyBufferExceeded,
    VramScheduler,
)

__all__ = [
    "HardwareScheduler",
    "MB_PER_GB",
    "PENDING_GRACE_MS",
    "SUPPORTED_TIERS",
    "TIER_EXCLUSIVE",
    "TIER_SHARED",
    "USABLE_MB",
    "acquire_gpu_lease",
    "hardware_vram_lock",
]


class HardwareScheduler(HardwareSchedulerQueries):
    def __init__(self, redis_client, owner_id: Optional[str] = None):
        self.redis = redis_client
        self._owner_id = owner_id
        # component_name -> (tier, VramScheduler, reservation_value,
        # lock_released) for every lock this instance currently holds, so
        # release_vram_lock can call .release() on the exact same (and
        # therefore same-owner_id) VramScheduler instance that acquired it,
        # and remove exactly the reservation value it wrote. lock_released
        # is None until the lock key's release has run, then its result, so
        # a retried release (its entry removal failed) doesn't repeat it.
        self._held_locks: dict = {}

    def usable_mb(self) -> float:
        """This machine's cumulative budget: the one the model host published
        (HERA-024-SUB-5-BUG-1 D15, vram_budget), else the fixed USABLE_MB."""
        return _usable_from(published_usable_mb(self.redis))

    def _redis_now_ms(self) -> int:
        """Redis server time, so every worker stamps and ages PENDING
        entries against one clock."""
        seconds, microseconds = self.redis.time()
        return int(seconds) * 1000 + int(microseconds) // 1000

    def _release_reservation(self, component_name: str, reservation_value: str) -> None:
        self.redis.eval(
            _RELEASE_RESERVATION_SCRIPT, 1, _RESERVATIONS_KEY, component_name, reservation_value
        )

    def _reconcile_reservations(self) -> None:
        """Drop any tracked reservation whose underlying VramScheduler
        lock no longer exists (expired via its own PX timeout after its
        owner crashed without calling release_vram_lock), so a stale
        entry can never permanently block the other tier or inflate the
        cumulative budget beyond what's actually held. A PENDING entry is
        left alone until PENDING_GRACE_MS has passed (see module
        docstring)."""
        raw = self.redis.hgetall(_RESERVATIONS_KEY)
        if not raw:
            return
        now_ms = self._redis_now_ms()
        for raw_name, raw_value in raw.items():
            value = _decode(raw_value)
            parsed = _parse_reservation(value)
            if parsed is None:
                continue
            _, _, lock_key_component, pending_created_ms = parsed
            if pending_created_ms is not None and now_ms - pending_created_ms <= PENDING_GRACE_MS:
                continue
            if self.redis.get(f"vram_lock:{lock_key_component}") is None:
                # Compare-and-HDEL on the value just read: if a new owner
                # re-reserved this name in between, their entry survives.
                self._release_reservation(_decode(raw_name), value)

    def acquire_vram_lock(
        self,
        component_name: str,
        required_vram_mb: int = 4000,
        tier: str = TIER_SHARED,
        lease_ms: int = DEFAULT_LOCK_TIMEOUT_MS,
    ) -> bool:
        if tier not in SUPPORTED_TIERS:
            raise ValueError(
                f"unsupported tier {tier!r}; expected one of {sorted(SUPPORTED_TIERS)}"
            )
        if component_name in self._held_locks:
            return False

        lock_key_component = LOCAL_GPU_RESOURCE_NAME if tier == TIER_EXCLUSIVE else component_name
        published = published_usable_mb(self.redis)
        usable_mb = _usable_from(published)
        # Built before anything is written, so an invalid size or lease
        # raises without leaving a pending reservation behind.
        scheduler = VramScheduler(
            self.redis,
            component_name=lock_key_component,
            required_vram_gb=required_vram_mb / MB_PER_GB,
            timeout_ms=lease_ms,
            owner_id=self._owner_id,
            usable_gb=None if published is None else published / MB_PER_GB,
        )

        self._reconcile_reservations()

        reservation_value = f"{tier}:{required_vram_mb}:{lock_key_component}|{uuid.uuid4().hex}"
        pending_value = f"{reservation_value}|p{self._redis_now_ms()}"

        reserved = self.redis.eval(
            _RESERVE_SCRIPT,
            1,
            _RESERVATIONS_KEY,
            component_name,
            required_vram_mb,
            tier,
            usable_mb,
            pending_value,
        )
        if reserved != 1:
            # -1/-2: Physical Law #4 Sequential Evacuation Rule violation.
            # -3: would breach the cumulative 10GB usable budget.
            # -4: another Tier 1 reservation is live.
            # -5: component_name is already reserved by another owner.
            return False

        try:
            acquired = scheduler.acquire()
        except VramSafetyBufferExceeded:
            acquired = False

        if not acquired:
            self._release_reservation(component_name, pending_value)
            return False

        confirmed = self.redis.eval(
            _CONFIRM_RESERVATION_SCRIPT,
            1,
            _RESERVATIONS_KEY,
            component_name,
            pending_value,
            reservation_value,
        )
        if confirmed != 1:
            # The pending entry outlived PENDING_GRACE_MS and was reconciled
            # away: holding the lock without a reservation would hide it
            # from every tier/budget check, so give the lock back.
            scheduler.release()
            return False

        self._held_locks[component_name] = (tier, scheduler, reservation_value, None)
        return True

    def release_vram_lock(self, component_name: str) -> bool:
        """Releases the lock key, then the reservation entry. A Redis error
        propagates and keeps the hold, so calling again finishes the release
        (P4-S2 review round two #1: a pinned resident's key never lapses, so
        a release that's given up on would leak it)."""
        held = self._held_locks.get(component_name)
        if held is None:
            return False

        tier, scheduler, reservation_value, released = held
        if released is None:
            released = scheduler.release()
            self._held_locks[component_name] = (tier, scheduler, reservation_value, released)
        self._release_reservation(component_name, reservation_value)
        del self._held_locks[component_name]
        return released

    def renew_vram_lock(self, component_name: str) -> bool:
        """Resets a held lock's lease to its full lease_ms. False if this
        instance doesn't hold it, or its key has expired or passed to
        another owner (the lease is lost). The reservation entry needs no
        renewal: it lives exactly as long as the lock key."""
        held = self._held_locks.get(component_name)
        if held is None:
            return False
        return held[1].renew()

    def confirm_vram_lock(self, component_name: str) -> bool:
        """Whether this instance still holds the lock, without touching its
        expiry: the heartbeat of a fit check's bound lease (P4-S2-FC), whose
        absolute deadline a renewal would move."""
        held = self._held_locks.get(component_name)
        if held is None:
            return False
        return held[1].confirm()
