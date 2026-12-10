# component: shared_mimo_hub
# role: vram_reservation_queries
# consumes: guardian/shared/hardware_reservations.py, guardian/shared/constants.py, redis
# produces: HardwareSchedulerQueries
# db_role: read_only

"""HardwareScheduler's read-only and maintenance operations (split out of
hardware_scheduler.py): the telemetry snapshot, the dry run the model host
uses before evicting, and the clean-up of a previous model host run's
reservations. A mixin: it uses the scheduler's redis, usable_mb() and
_reconcile_reservations()."""

from guardian.shared.constants import LOCAL_GPU_RESOURCE_NAME
from guardian.shared.hardware_reservations import (
    _RELEASE_STALE_SCRIPT,
    _RESERVATIONS_KEY,
    _RESERVE_SCRIPT,
    SUPPORTED_TIERS,
    TIER_EXCLUSIVE,
    _decode,
    _parse_reservation,
)


class HardwareSchedulerQueries:
    def get_active_reservations(self) -> dict:
        """Read-only reservation snapshot (HERA-REM-002-SUB-2), for
        telemetry callers that need to report
        what's actually reserved right now without acquiring or holding
        anything themselves. Reconciles stale entries first (see
        _reconcile_reservations) so a crashed owner's expired-but-never-
        released reservation is never reported as still live. Returns
        {component_name: {"tier": str, "required_mb": int}}."""
        self._reconcile_reservations()
        raw = self.redis.hgetall(_RESERVATIONS_KEY)
        reservations = {}
        for raw_name, raw_value in raw.items():
            name = _decode(raw_name)
            parsed = _parse_reservation(_decode(raw_value))
            if parsed is None:
                continue
            tier, mb, _, _ = parsed
            reservations[name] = {"tier": tier, "required_mb": int(mb)}
        return reservations

    def would_reserve(
        self, component_name: str, required_vram_mb: int, tier: str, releasing=()
    ) -> bool:
        """Whether acquire_vram_lock would succeed if the entries named in
        releasing were gone. A dry run of the same reserve script, so the
        rules live in one place, plus acquire's other refusal: the lock key
        it needs is already held by someone not being released. It reserves
        nothing; like acquire, it first reconciles away stale entries. Lets
        the model host (HERA-024-SUB-6B) skip evictions that can't help."""
        if tier not in SUPPORTED_TIERS:
            raise ValueError(f"unsupported tier {tier!r}")
        self._reconcile_reservations()
        usable_mb = self.usable_mb()
        lock_component = LOCAL_GPU_RESOURCE_NAME if tier == TIER_EXCLUSIVE else component_name
        if self.redis.exists(f"vram_lock:{lock_component}"):
            releasing_locks = set()
            for name in releasing:
                parsed = _parse_reservation(_decode(self.redis.hget(_RESERVATIONS_KEY, name) or ""))
                if parsed is not None:
                    releasing_locks.add(parsed[2])
            if lock_component not in releasing_locks:
                return False
        verdict = self.redis.eval(
            _RESERVE_SCRIPT,
            1,
            _RESERVATIONS_KEY,
            component_name,
            required_vram_mb,
            tier,
            usable_mb,
            "",
            "dry",
            *releasing,
        )
        return verdict == 1

    def release_stale_reservations(self, prefix: str, previous_owner_id: str, vet=None) -> list:
        """Clears reservations a previous run of this owner left behind
        (HERA-024-SUB-6B: the model host's resident_* entries after a
        crash), without waiting for their leases to lapse. Only entries
        whose name starts with prefix are touched, and only a lock key still
        held by previous_owner_id (or already gone) is removed, so another
        holder's lock is never taken. Returns the names cleared.

        vet, if given, is called once, before anything is released, with the
        names whose lock key previous_owner_id still holds: the ones a live
        process may stand behind (a pinned model host resident, P4-S2). It
        raises to release nothing. An entry whose lock key is already gone
        isn't vetted: reconciliation would drop it anyway. A PENDING entry
        is never touched: it may be another live owner's acquisition before
        its key is set (the fit-check CLI's fit_check_cli_* under the
        fit_check_ prefix), and reconciliation drops it after
        PENDING_GRACE_MS if it is abandoned (P4-S2-FC review 2 #5)."""
        entries = []
        for raw_name, raw_value in self.redis.hgetall(_RESERVATIONS_KEY).items():
            name, value = _decode(raw_name), _decode(raw_value)
            parsed = _parse_reservation(value)
            if not name.startswith(prefix) or parsed is None or parsed[3] is not None:
                continue
            entries.append((name, value, f"vram_lock:{parsed[2]}"))
        if vet is not None:
            vet(
                [
                    name
                    for name, _, lock_key in entries
                    if _decode(self.redis.get(lock_key) or "") == previous_owner_id
                ]
            )
        cleared = []
        for name, value, lock_key in entries:
            removed = self.redis.eval(
                _RELEASE_STALE_SCRIPT,
                2,
                _RESERVATIONS_KEY,
                lock_key,
                name,
                value,
                previous_owner_id,
            )
            if removed == 1:
                cleared.append(name)
        return cleared
