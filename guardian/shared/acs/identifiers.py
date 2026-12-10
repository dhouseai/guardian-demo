# component: shared_acs
# role: acs_uuid_and_timestamp_syntax
# consumes: none
# produces: is_uuid, uuid_key, session_uuid_bytes, new_request_id, parse_timestamp, format_timestamp
# db_role: none

"""Identifier and timestamp syntax (T02 spec §6; decisions T02-3, T02-8).

UUIDs: the hyphenated 8-4-4-4-12 hexadecimal form only, any letter case
(mixed case included, OI-10), matched over the whole string with ASCII
classes. uuid.UUID() alone is not a validator (it takes braces, urn:uuid:
and bare hex); it is used only to get bytes after the match. No version or
variant check. Builders emit lowercase; comparisons use lowercase; signatures
cover the string exactly as received. A session_id must also not be the nil
or max UUID (OI-10): a shared constant would give many sessions one key.

Timestamps: RFC 3339 date-time (OI-11), the narrower of the prose's "ISO
8601" and the schema's format. T and Z in either case; offset Z or +/-hh:mm;
1 to 9 fractional digits (beyond microseconds they are truncated); calendar
dates checked; a leap second (60) is refused, a documented deviation, since
datetime can't hold it; year 0000 likewise. Only syntax is T02's: the skew
window is T03's."""

import re
import uuid
from datetime import datetime, timedelta, timezone

from guardian.shared.acs.errors import AcsError

_UUID = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}", re.ASCII)
_RESERVED_SESSION_IDS = frozenset({
    "00000000-0000-0000-0000-000000000000",
    "ffffffff-ffff-ffff-ffff-ffffffffffff",
})
_UUID_KEY_PREFIXES = ("params", "result")
_TIMESTAMP = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?"
    r"(?:[Zz]|([+-])(\d{2}):(\d{2}))",
    re.ASCII,
)


def is_uuid(value) -> bool:
    return type(value) is str and _UUID.fullmatch(value) is not None


def uuid_key(value: str, *, prefix: str) -> str:
    """The comparison form of a UUID string (lowercase). T03's replay check
    and T07's request/response correlation compare these. `prefix` is where
    the value came from ("params" or "result"), so a malformed one is
    AcsError("<prefix>.uuid_format") and maps by location."""
    if prefix not in _UUID_KEY_PREFIXES:
        raise ValueError("prefix must be 'params' or 'result'")
    if not is_uuid(value):
        raise AcsError(f"{prefix}.uuid_format")
    return value.lower()


def is_reserved_session_id(value: str) -> bool:
    return value.lower() in _RESERVED_SESSION_IDS


def session_uuid_bytes(session_id) -> bytes:
    """The 16-byte RFC 9562 network-order form of a valid session_id (T02-7),
    or AcsError("sig.session_id_invalid")."""
    if not is_uuid(session_id) or is_reserved_session_id(session_id):
        raise AcsError("sig.session_id_invalid")
    return uuid.UUID(session_id).bytes


def new_request_id() -> str:
    """A lowercase random (version 4, os.urandom) UUID."""
    return str(uuid.uuid4())


def parse_timestamp(value) -> datetime:
    """An aware UTC datetime, or AcsError("params.timestamp_format")."""
    match = _TIMESTAMP.fullmatch(value) if type(value) is str else None
    if match is None:
        raise AcsError("params.timestamp_format")
    year, month, day, hour, minute, second, fraction, sign, off_h, off_m = match.groups()
    micro = int((fraction or "0").ljust(6, "0")[:6])
    try:
        if int(off_h or 0) > 23 or int(off_m or 0) > 59:
            raise ValueError("offset out of range")
        local = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second),
                         micro, tzinfo=timezone.utc)
        offset = timedelta(hours=int(off_h or 0), minutes=int(off_m or 0))
        return local - offset if sign == "+" else local + offset
    except (ValueError, OverflowError):
        raise AcsError("params.timestamp_format") from None


def format_timestamp(moment: datetime) -> str:
    """YYYY-MM-DDTHH:MM:SS.sssZ in UTC, from an aware datetime."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    utc = moment.astimezone(timezone.utc)
    return (f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}T{utc.hour:02d}:{utc.minute:02d}:"
            f"{utc.second:02d}.{utc.microsecond // 1000:03d}Z")
