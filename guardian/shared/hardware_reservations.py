# component: shared_mimo_hub
# role: vram_reservation_record
# consumes: guardian/shared/vram_scheduler.py, redis
# produces: TIER_EXCLUSIVE, TIER_SHARED, SUPPORTED_TIERS, MB_PER_GB, USABLE_MB, PENDING_GRACE_MS,
#           set_owned_key_expiry
# db_role: none

"""The reservation record HardwareScheduler keeps (split out of
hardware_scheduler.py, which re-exports the public names): the tiers, the
budget constants, the value format and the Lua scripts that are the one
place the admission rules are written.

VramScheduler's own per-request check only ever sees one request in
isolation, so on its own it cannot enforce either half of Physical
Law #4: it can't stop a Tier 2 lock from being granted while Tier 1 is
exclusively held (or vice versa), and it can't stop several small Tier 2
requests from individually clearing the per-request check while summing
past the 10GB usable ceiling together. A single Redis hash
(`vram_lock:active_reservations`, component_name ->
"{tier}:{required_mb}:{underlying_lock_key}") and one atomic Lua script
close both gaps: in one round trip it computes the live cumulative total
plus whether either tier is currently represented, and only records the
new reservation if the request violates neither the Sequential Evacuation
Rule (no Tier 1 while Tier 2 is live, no Tier 2 while Tier 1 is live) nor
the cumulative 10GB budget.

HERA-022 ownership hardening: every reservation value carries a unique
owner token, and a reservation entry is only ever removed through an
atomic Lua compare-and-HDEL against the exact value read or written — the
reservation-hash analogue of VramScheduler's compare-and-delete lock
release — so a failed acquisition or a release only ever removes the
caller's own entry. The reserve script also refuses a component name that
is already reserved (instead of overwriting it) and refuses an exclusive
request while another exclusive reservation is live.

Reservations are two-phase, because the reserve script's HSET and
VramScheduler's SET NX of the lock key are separate round trips. A new
entry is first written PENDING ("{tier}:{mb}:{lock_key}|{token}|p{ms}",
stamped with Redis server time) and only confirmed ("...|{token}") once
the lock key is set. Reconciliation (HardwareScheduler) drops a CONFIRMED
entry as soon as its lock key is gone, but a PENDING entry only after
PENDING_GRACE_MS, so another worker's reconcile can't delete a reservation
in the gap between those two round trips, while a crash in that gap still
self-heals.
"""

import re
from typing import Optional, Tuple

from guardian.shared.vram_scheduler import VRAM_CEILING_GB, VRAM_SAFETY_BUFFER_GB

TIER_EXCLUSIVE = "exclusive"
TIER_SHARED = "shared"
SUPPORTED_TIERS = frozenset({TIER_EXCLUSIVE, TIER_SHARED})

MB_PER_GB = 1000.0
USABLE_MB = (VRAM_CEILING_GB - VRAM_SAFETY_BUFFER_GB) * MB_PER_GB

_RESERVATIONS_KEY = "vram_lock:active_reservations"
# How long a PENDING reservation (reserved, lock key not yet set) is
# protected from reconciliation. Far above one Redis round trip.
PENDING_GRACE_MS = 5_000

# tier:mb:lock_key, then optionally |token (32 hex) and |p{created_ms}. The
# lock key is matched lazily so a component name containing "|" parses
# correctly — only a trailing |<32 hex> is taken as the owner token.
_RESERVATION_PATTERN = re.compile(r"^([a-z]+):(\d+):(.*?)(?:\|([0-9a-f]{32})(?:\|p(\d+))?)?$", re.S)

# KEYS[1] = reservations hash. ARGV: [1]=component_name, [2]=requested_mb,
# [3]=requesting tier, [4]=usable_mb budget, [5]="tier:mb:lock_key" value
# to record on success. Returns 1 on success; -1 if Tier 2 is live and a
# Tier 1 request came in; -2 if Tier 1 is live and a Tier 2 request came
# in; -3 if the cumulative budget would be exceeded; -4 if another Tier 1
# reservation is live; -5 if component_name is already reserved.
# Optional dry run (HERA-024-SUB-6B, would_reserve): ARGV[6]="dry" returns
# the same verdict without writing anything, and ARGV[7..] name entries to
# treat as already released. The one place these rules are written.
_RESERVE_SCRIPT = """
if redis.call("HEXISTS", KEYS[1], ARGV[1]) == 1 then
    return -5
end
local ignored = {}
for i = 7, #ARGV do
    ignored[ARGV[i]] = true
end
local entries = redis.call("HGETALL", KEYS[1])
local total = 0
local has_shared = false
local has_exclusive = false
for i = 1, #entries, 2 do
    if not ignored[entries[i]] then
        local tier, mb = string.match(entries[i + 1], "^(%a+):(%d+):")
        total = total + tonumber(mb)
        if tier == "shared" then
            has_shared = true
        elseif tier == "exclusive" then
            has_exclusive = true
        end
    end
end

local requesting_tier = ARGV[3]
if requesting_tier == "exclusive" and has_exclusive then
    return -4
end
if requesting_tier == "exclusive" and has_shared then
    return -1
end
if requesting_tier == "shared" and has_exclusive then
    return -2
end
if total + tonumber(ARGV[2]) > tonumber(ARGV[4]) then
    return -3
end
if ARGV[6] == "dry" then
    return 1
end

redis.call("HSET", KEYS[1], ARGV[1], ARGV[5])
return 1
"""

# KEYS[1] = reservations hash. ARGV: [1]=component_name, [2]=the exact
# value the caller wrote. Deletes the entry only if it still holds that
# value, so nobody can remove a reservation they don't own.
_RELEASE_RESERVATION_SCRIPT = """
if redis.call("HGET", KEYS[1], ARGV[1]) == ARGV[2] then
    return redis.call("HDEL", KEYS[1], ARGV[1])
else
    return 0
end
"""

# KEYS[1] = reservations hash. ARGV: [1]=component_name, [2]=the PENDING
# value the caller wrote, [3]=its CONFIRMED value. Returns 1 if confirmed,
# 0 if the pending entry is no longer there.
_CONFIRM_RESERVATION_SCRIPT = """
if redis.call("HGET", KEYS[1], ARGV[1]) == ARGV[2] then
    redis.call("HSET", KEYS[1], ARGV[1], ARGV[3])
    return 1
else
    return 0
end
"""


# KEYS[1] = reservations hash, KEYS[2] = the entry's lock key. ARGV: [1]=
# component_name, [2]=the exact value read, [3]=the previous owner id.
# Deletes the lock key only if that owner still holds it, then the entry
# only if the lock key is gone and the entry is unchanged. Returns 1 if the
# entry was removed.
_RELEASE_STALE_SCRIPT = """
if redis.call("GET", KEYS[2]) == ARGV[3] then
    redis.call("DEL", KEYS[2])
end
if redis.call("EXISTS", KEYS[2]) == 0 and redis.call("HGET", KEYS[1], ARGV[1]) == ARGV[2] then
    return redis.call("HDEL", KEYS[1], ARGV[1])
end
return 0
"""

# KEYS[1] = reservations hash, KEYS[2] = the entry's lock key. ARGV: [1]=
# component_name, [2]=the entry's value as read, [3]=the owner id, [4]=an
# absolute deadline (Unix ms) for PEXPIREAT, or "" for PERSIST. Changes the
# key's expiry only if the entry is unchanged and the owner still holds the
# key. Returns 1 if changed.
_SET_KEY_EXPIRY_SCRIPT = """
if redis.call("HGET", KEYS[1], ARGV[1]) ~= ARGV[2] then
    return 0
end
if redis.call("GET", KEYS[2]) ~= ARGV[3] then
    return 0
end
if ARGV[4] == "" then
    redis.call("PERSIST", KEYS[2])
else
    redis.call("PEXPIREAT", KEYS[2], ARGV[4])
end
return 1
"""


def set_owned_key_expiry(
    redis_client, name: str, owner_id: str, deadline_ms: Optional[int] = None
) -> Optional[Tuple[str, str]]:
    """Gives a confirmed reservation's lock key no expiry (deadline_ms None:
    a resident's pin) or an absolute one (Unix ms: a fit check's bound), if
    owner_id still holds it. (the entry's value, the lock key) if done; None
    if the entry is gone, pending or changed, or the key isn't the owner's.
    The entry is parsed here, so the lock key is in KEYS. A Redis error
    propagates."""
    value = _decode(redis_client.hget(_RESERVATIONS_KEY, name) or "")
    parsed = _parse_reservation(value) if value else None
    if parsed is None or parsed[3] is not None:
        return None
    lock = f"vram_lock:{parsed[2]}"
    expiry = "" if deadline_ms is None else deadline_ms
    keys = (_RESERVATIONS_KEY, lock, name, value, owner_id, expiry)
    return (value, lock) if redis_client.eval(_SET_KEY_EXPIRY_SCRIPT, 2, *keys) == 1 else None


def _usable_from(published) -> float:
    """The published budget, else the fixed USABLE_MB."""
    return USABLE_MB if published is None else float(published)


def _decode(value) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _parse_reservation(value: str) -> Optional[Tuple[str, str, str, Optional[int]]]:
    """(tier, mb, lock_key_component, pending_created_ms) from a
    reservation value; pending_created_ms is None for a confirmed (or
    pre-HERA-022, tokenless) entry."""
    match = _RESERVATION_PATTERN.match(value)
    if match is None:
        return None
    tier, mb, lock_key, _, pending_ms = match.groups()
    return tier, mb, lock_key, int(pending_ms) if pending_ms else None
