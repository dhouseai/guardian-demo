# component: shared_mimo_hub
# role: gpu_lease_heartbeat
# consumes: redis
# produces: GpuLease, REQUEST_MAX_HOLD_S, FIT_CHECK_MAX_HOLD_S, LEASED, PINNED, BOUND
# db_role: none

"""Renewable GPU leases (HERA-024-SUB-6A).

Every HardwareScheduler reservation sits on a VramScheduler lock key with a
PX lease (30 seconds by default). A holder that ran longer used to lose the
key, and the next acquire_vram_lock then reconciled its reservation away
while it was still on the GPU. GpuLease renews the lease from a daemon
thread every lease_ms / 3 while the holder runs:

- Crash safety is unchanged: the thread dies with its process, and the key
  still expires within lease_ms, so reconciliation still self-heals. The
  exception is a model host resident, whose key is pinned (no expiry) so a
  dead host's orphaned llama-server stays counted until the host's next
  start reconciles it (the model host's server half). Renewing a pinned key
  only confirms ownership, and a Redis outage doesn't lose a pinned lease:
  its key can't lapse meanwhile, so only a renewal that finds it gone does.
- A fit check's lease is bound instead (P4-S2-FC, by the model host's server half):
  its key has an absolute expiry 30 minutes after it was taken. Its
  heartbeat only confirms ownership (confirm_vram_lock), never renews, so
  the deadline never moves; like a pinned lease, an outage before the
  deadline doesn't lose it.
- key_policy says which of the three a lease's key is (LEASED, PINNED or
  BOUND, set by whoever changes the key's expiry); the heartbeat reads it
  each round, since a resident is pinned after its heartbeat starts.
- max_hold_s caps the whole hold (R3). After it the lease is no longer
  renewed and expires, so a stuck holder can't keep the GPU forever.
- A Redis error during a renewal is retried until the lease would have
  expired. After that, or when a renewal finds the key gone or held by
  another owner, the lease is lost: logged at error level and recorded on
  lease_lost. The holder finishes its work and flags the result (R4).

The scheduler is duck-typed (renew_vram_lock, confirm_vram_lock and
release_vram_lock by component name) because hardware_scheduler imports this module.
"""

import logging
import threading
import time
from typing import Any, Callable, Optional

import redis

logger = logging.getLogger(__name__)

# R3 maximum holds for request-scoped leases.
REQUEST_MAX_HOLD_S = 15 * 60  # a chat request, or a model host session
FIT_CHECK_MAX_HOLD_S = 30 * 60  # a fit-check measurement (HERA-024-SUB-5-BUG-1)

# What a lease's key is (GpuLease.key_policy): an ordinary PX lease, renewed;
# pinned (no expiry: renewing only confirms); or bound (an absolute expiry:
# the heartbeat only confirms, with confirm_vram_lock, so it never moves).
LEASED, PINNED, BOUND = "leased", "pinned", "bound"

RENEWALS_PER_LEASE = 3
# How long release waits for a renewal in flight before releasing anyway. A
# late renewal can't revive the lock: it only extends a key its owner still
# holds, and the heartbeat ignores its result once stopping.
STOP_JOIN_TIMEOUT_S = 1.0
# After a failed renewal, retry this many times per renewal interval.
RETRIES_PER_INTERVAL = 4


class GpuLease:
    """One held reservation's lease. start() begins the heartbeat; release()
    stops it and releases the reservation. lease_lost is final after
    release(): it is also set when the release finds the lock already gone
    (an unrenewed lease that lapsed, or one left to expire at max_hold_s)."""

    def __init__(
        self,
        scheduler: Any,
        component_name: str,
        lease_ms: int,
        max_hold_s: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if lease_ms <= 0:
            raise ValueError(f"lease_ms must be positive, got {lease_ms}")
        if max_hold_s is not None and max_hold_s <= 0:
            raise ValueError(f"max_hold_s must be positive, got {max_hold_s}")
        self.component_name = component_name
        self.lease_ms = lease_ms
        self.max_hold_s = max_hold_s
        self.lease_lost = False
        self.max_hold_reached = False
        # PINNED for a model host resident, BOUND for a fit check (the host's server half)
        # (before the heartbeat starts). Either way a Redis outage can't lose
        # the lease; only a renewal or confirmation that finds the key gone does.
        self.key_policy = LEASED
        self._scheduler = scheduler
        self._clock = clock
        # Taken before the lock is acquired, so both the hold and the time
        # since the last renewal are over-estimated, never under.
        self._started = clock()
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_renewing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> "GpuLease":
        self._thread = threading.Thread(
            target=self._run, name=f"gpu-lease-{self.component_name}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stops renewing. Waits up to STOP_JOIN_TIMEOUT_S for a renewal in
        flight, so a hung Redis call doesn't hold up the caller for a lease."""
        self._stopping.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=min(self.lease_ms / 1000, STOP_JOIN_TIMEOUT_S))

    def release(self) -> bool:
        """Stops the heartbeat, then releases the reservation. A Redis error
        from the release propagates."""
        self.stop()
        released = self._scheduler.release_vram_lock(self.component_name)
        if not released:
            self.mark_lost("the lock had expired or changed owner before release")
        return released

    def mark_lost(self, reason: str) -> None:
        if self.lease_lost:
            return
        self.lease_lost = True
        logger.error(
            "GPU lease %s lost: %s. The work finishes, but another holder may "
            "already be on the GPU.",
            self.component_name,
            reason,
        )

    def _run(self) -> None:
        try:
            self._heartbeat()
        except Exception:
            logger.exception("GPU lease %s heartbeat failed", self.component_name)
            self.mark_lost("the heartbeat failed")

    def _heartbeat(self) -> None:
        lease_s = self.lease_ms / 1000
        interval = lease_s / RENEWALS_PER_LEASE
        last_renewed = self._started
        wait = interval
        quiet = False  # a pinned lease's long outage: warned once, retrying at the normal pace
        while not self._stopping.wait(wait):
            attempted = self._clock()
            if self.max_hold_s is not None and attempted - self._started >= self.max_hold_s:
                self.max_hold_reached = True
                logger.error(
                    "GPU lease %s reached its %ss maximum hold; no longer renewing",
                    self.component_name,
                    self.max_hold_s,
                )
                return
            error = None
            policy = self.key_policy  # read each time: a resident is pinned after it starts
            durable = policy != LEASED  # its key can't lapse during an outage
            scheduler = self._scheduler
            check = scheduler.confirm_vram_lock if policy == BOUND else scheduler.renew_vram_lock
            try:
                renewed = check(self.component_name)
            except redis.exceptions.RedisError as exc:
                renewed, error = False, exc
            if self._stopping.is_set():
                return  # released meanwhile: the result means nothing now
            if renewed:
                if quiet:
                    logger.warning("renewing GPU lease %s works again", self.component_name)
                last_renewed, wait, quiet = attempted, interval, False
            elif error is None:
                self.mark_lost("the lock key is gone or held by another owner")
                return
            elif self._clock() - last_renewed >= lease_s and not durable:
                self.mark_lost(f"Redis unreachable for a whole lease ({error})")
                return
            elif self._clock() - last_renewed >= lease_s:  # pinned or bound: it can't lapse
                if not quiet:  # review round two #5: one warning per outage, not one per retry
                    logger.warning(
                        "%s GPU lease %s has failed for a whole lease (%s); its key can't "
                        "lapse, so retrying every %gs without further warnings",
                        "confirming bound" if policy == BOUND else "renewing pinned",
                        self.component_name,
                        error,
                        interval,
                    )
                quiet, wait = True, interval
            else:
                logger.warning(
                    "renewing GPU lease %s failed (%s); retrying", self.component_name, error
                )
                wait = interval / RETRIES_PER_INTERVAL
