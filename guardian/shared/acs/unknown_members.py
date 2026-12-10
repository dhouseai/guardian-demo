# component: shared_acs
# role: acs_unknown_member_handling_u9
# consumes: decoded_envelopes
# produces: unknown_top_level_members, log_unknown_members, escape_member_name
# db_role: none

"""U-9 (decision T02-1): the pinned prose governs over the envelopes'
top-level additionalProperties false. Unknown top-level members are ignored
for processing, logged by name only (never their values), kept in the signed
input, and absent from the copy that is schema-validated.

Logging detail (OI-9): logger "guardian.shared.acs.unknown_members", WARNING, one
record per envelope; at most 16 names, each escaped (backslash, double quote,
non-printable ASCII and every non-ASCII character as \\uXXXX, or \\UXXXXXXXX
above U+FFFF) and capped at 64 code points with a truncation marker, plus the
total count. Only top-level members are logged: nested unknown members are
accepted by the pinned schemas and ignored silently."""

import logging

from guardian.shared.acs.schemas import top_level_members

_log = logging.getLogger(__name__)

MAX_LOGGED_NAMES = 16
MAX_NAME_CODE_POINTS = 64
TRUNCATION_MARKER = "...[truncated]"


def unknown_top_level_members(envelope: dict, kind: str) -> tuple:
    """The member names the envelope schema doesn't define, in received order."""
    known = top_level_members(kind)
    return tuple(name for name in envelope if name not in known)


def escape_member_name(name: str) -> str:
    """A log-safe rendering of an attacker-chosen name (ASCII only)."""
    out = []
    for char in name[:MAX_NAME_CODE_POINTS]:
        point = ord(char)
        if 0x20 <= point <= 0x7E and char not in '\\"':
            out.append(char)
        elif point <= 0xFFFF:
            out.append(f"\\u{point:04x}")
        else:
            out.append(f"\\U{point:08x}")
    if len(name) > MAX_NAME_CODE_POINTS:
        out.append(TRUNCATION_MARKER)
    return '"' + "".join(out) + '"'


def log_unknown_members(kind: str, names: tuple) -> None:
    if not names:
        return
    shown = ", ".join(escape_member_name(n) for n in names[:MAX_LOGGED_NAMES])
    more = len(names) - MAX_LOGGED_NAMES
    suffix = f" (+{more} more)" if more > 0 else ""
    _log.warning("ACS %s envelope: %d unknown top-level member(s) ignored: %s%s",
                 kind, len(names), shown, suffix)
