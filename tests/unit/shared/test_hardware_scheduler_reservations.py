# component: shared_test_suite
# role: hardware_scheduler_reservation_snapshot_verification_gate
# consumes: guardian/shared/hardware_scheduler.py
# produces: pytest_results
# db_role: none

"""Covers HardwareScheduler.get_active_reservations() (HERA-REM-002-
SUB-2's read-only telemetry seam), outside the M8 production gate's own
fixed RED-baseline TestHardwareSchedulerLuaRelease test set."""

import fakeredis

from guardian.shared.hardware_scheduler import (
    PENDING_GRACE_MS,
    TIER_EXCLUSIVE,
    TIER_SHARED,
    HardwareScheduler,
)


class TestGetActiveReservations:
    def test_empty_when_nothing_is_held(self):
        scheduler = HardwareScheduler(fakeredis.FakeStrictRedis())

        assert scheduler.get_active_reservations() == {}

    def test_reflects_a_held_reservation_by_component_name(self):
        scheduler = HardwareScheduler(fakeredis.FakeStrictRedis())
        scheduler.acquire_vram_lock("worker_a", required_vram_mb=4000, tier=TIER_SHARED)

        reservations = scheduler.get_active_reservations()

        assert reservations == {"worker_a": {"tier": "shared", "required_mb": 4000}}
        scheduler.release_vram_lock("worker_a")

    def test_reflects_multiple_simultaneous_shared_reservations(self):
        scheduler = HardwareScheduler(fakeredis.FakeStrictRedis())
        scheduler.acquire_vram_lock("worker_a", required_vram_mb=2000, tier=TIER_SHARED)
        scheduler.acquire_vram_lock("worker_b", required_vram_mb=3000, tier=TIER_SHARED)

        reservations = scheduler.get_active_reservations()

        assert reservations == {
            "worker_a": {"tier": "shared", "required_mb": 2000},
            "worker_b": {"tier": "shared", "required_mb": 3000},
        }

    def test_released_reservation_is_gone(self):
        scheduler = HardwareScheduler(fakeredis.FakeStrictRedis())
        scheduler.acquire_vram_lock("worker_a", required_vram_mb=4000, tier=TIER_SHARED)
        scheduler.release_vram_lock("worker_a")

        assert scheduler.get_active_reservations() == {}

    def test_exclusive_tier_reservation_is_reported(self):
        redis_client = fakeredis.FakeStrictRedis()
        scheduler = HardwareScheduler(redis_client)
        scheduler.acquire_vram_lock("gpu_trainer", required_vram_mb=9000, tier=TIER_EXCLUSIVE)

        reservations = scheduler.get_active_reservations()

        assert reservations["gpu_trainer"]["tier"] == "exclusive"
        assert reservations["gpu_trainer"]["required_mb"] == 9000

    def test_stale_reservation_from_a_crashed_owner_is_reconciled_away(self):
        """A crashed owner's VramScheduler lock expires via its own PX
        timeout without ever calling release_vram_lock — the leftover
        reservation-hash entry must be dropped, not reported as still
        live, the next time anything calls get_active_reservations()."""
        redis_client = fakeredis.FakeStrictRedis()
        scheduler = HardwareScheduler(redis_client)
        scheduler.acquire_vram_lock("worker_a", required_vram_mb=4000, tier=TIER_SHARED)
        # Simulate the underlying VramScheduler lock having already
        # expired (crash before release_vram_lock was ever called).
        redis_client.delete("vram_lock:worker_a")

        assert scheduler.get_active_reservations() == {}


class TestReservationOwnership:
    """HERA-022 hardening: reservation entries are only ever removed by
    the owner that wrote them (atomic compare-and-HDEL), and a second
    exclusive reservation is refused while one is live."""

    def test_second_exclusive_reservation_is_refused_while_one_is_live(self):
        redis_client = fakeredis.FakeStrictRedis()
        first, second = HardwareScheduler(redis_client), HardwareScheduler(redis_client)

        assert first.acquire_vram_lock("pg_execution_a", 2000, tier=TIER_EXCLUSIVE) is True
        assert second.acquire_vram_lock("pg_execution_b", 2000, tier=TIER_EXCLUSIVE) is False
        assert set(first.get_active_reservations()) == {"pg_execution_a"}

    def test_failed_same_name_acquire_never_deletes_the_holders_reservation(self):
        """The reservation-corruption scenario: two workers using the SAME
        component name. The loser must not wipe the winner's entry."""
        redis_client = fakeredis.FakeStrictRedis()
        holder, loser = HardwareScheduler(redis_client), HardwareScheduler(redis_client)
        assert holder.acquire_vram_lock("pg_execution", 2000, tier=TIER_EXCLUSIVE) is True

        assert loser.acquire_vram_lock("pg_execution", 2000, tier=TIER_EXCLUSIVE) is False

        assert set(holder.get_active_reservations()) == {"pg_execution"}
        # With Tier 1 still recorded, a Tier 2 request stays blocked.
        assert loser.acquire_vram_lock("ornith_9b", 2000, tier=TIER_SHARED) is False

    def test_same_name_shared_reservation_is_not_overwritten(self):
        redis_client = fakeredis.FakeStrictRedis()
        holder, other = HardwareScheduler(redis_client), HardwareScheduler(redis_client)
        assert holder.acquire_vram_lock("student", 3000, tier=TIER_SHARED) is True
        before = redis_client.hget("vram_lock:active_reservations", "student")

        assert other.acquire_vram_lock("student", 1000, tier=TIER_SHARED) is False
        assert redis_client.hget("vram_lock:active_reservations", "student") == before

    def test_release_only_removes_the_callers_own_entry(self):
        redis_client = fakeredis.FakeStrictRedis()
        scheduler = HardwareScheduler(redis_client)
        scheduler.acquire_vram_lock("worker", 2000, tier=TIER_SHARED)
        # Someone else's entry now sits under the same name (e.g. after a
        # stale-entry reconcile and re-reservation).
        redis_client.hset(
            "vram_lock:active_reservations", "worker", "shared:2000:worker|someone-else"
        )

        scheduler.release_vram_lock("worker")

        assert redis_client.hget("vram_lock:active_reservations", "worker") == (
            b"shared:2000:worker|someone-else"
        )

    def test_reservation_values_carry_a_unique_owner_token(self):
        redis_client = fakeredis.FakeStrictRedis()
        scheduler = HardwareScheduler(redis_client)
        scheduler.acquire_vram_lock("worker", 2000, tier=TIER_SHARED)

        value = redis_client.hget("vram_lock:active_reservations", "worker").decode()

        assert value.startswith("shared:2000:worker|") and len(value.split("|")[1]) == 32
        assert scheduler.get_active_reservations() == {
            "worker": {"tier": "shared", "required_mb": 2000}
        }


class TestTwoPhaseReservation:
    """A reservation is written PENDING before its lock key exists; another
    worker's reconcile must not delete it in that gap."""

    TOKEN = "0" * 32

    def _pending(self, redis_client, name, age_ms):
        now_ms = HardwareScheduler(redis_client)._redis_now_ms()
        value = f"shared:3000:{name}|{self.TOKEN}|p{now_ms - age_ms}"
        redis_client.hset("vram_lock:active_reservations", name, value)

    def test_fresh_pending_reservation_survives_another_workers_reconcile(self):
        redis_client = fakeredis.FakeStrictRedis()
        self._pending(redis_client, "student", age_ms=0)  # lock key not set yet

        reservations = HardwareScheduler(redis_client).get_active_reservations()

        assert reservations == {"student": {"tier": "shared", "required_mb": 3000}}
        # ...and it still counts: a Tier 1 request is refused while it's live.
        assert (
            HardwareScheduler(redis_client).acquire_vram_lock("qwen", 2000, tier=TIER_EXCLUSIVE)
            is False
        )

    def test_abandoned_pending_reservation_is_reconciled_after_grace(self):
        redis_client = fakeredis.FakeStrictRedis()
        self._pending(redis_client, "student", age_ms=PENDING_GRACE_MS + 1_000)

        assert HardwareScheduler(redis_client).get_active_reservations() == {}

    def test_successful_acquire_leaves_a_confirmed_reservation(self):
        redis_client = fakeredis.FakeStrictRedis()
        HardwareScheduler(redis_client).acquire_vram_lock("worker", 2000, tier=TIER_SHARED)

        value = redis_client.hget("vram_lock:active_reservations", "worker").decode()

        assert "|p" not in value

    def test_component_name_containing_a_pipe_is_not_reconciled_while_live(self):
        redis_client = fakeredis.FakeStrictRedis()
        scheduler = HardwareScheduler(redis_client)
        assert scheduler.acquire_vram_lock("student|a", 2000, tier=TIER_SHARED) is True

        # A second worker's reconcile must find the lock key vram_lock:student|a.
        reservations = HardwareScheduler(redis_client).get_active_reservations()

        assert reservations == {"student|a": {"tier": "shared", "required_mb": 2000}}
