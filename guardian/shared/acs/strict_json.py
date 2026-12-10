# component: shared_acs
# role: acs_strict_json_decoder
# consumes: raw_bytes
# produces: decode_json
# db_role: none

"""Strict decoding of received ACS bytes (T02 spec §3, steps P1 to P5).

P1 size cap (the caller's), P2 strict UTF-8 (bytes are never handed to
json.loads, which would auto-detect UTF-16/32), P3 no byte-order mark, P4 a
nesting pre-scan (depth above 64 is refused before the recursive parser runs;
a RecursionError is still caught), P5 json.loads with control characters
refused, duplicate member names refused, NaN/Infinity tokens and non-finite
numbers (1e400) refused, and Python's integer digit limit as a parse failure.

The value-domain walk (P6) and the top-level shape check (P7) are in
domain.py and envelope.py. Every failure raises AcsError("parse.*")."""

import json
import math
import re

from guardian.shared.acs.errors import AcsError

MAX_DEPTH = 64

# A JSON string literal (escapes included) or one bracket. Strings are matched
# whole so brackets inside them don't count towards depth. The closing quote is
# optional: a string that never closes consumes the rest of the text instead of
# failing and being retried from the next quote, which made the scan quadratic.
# Such text is never valid JSON, so json.loads refuses it after the scan.
_DEPTH_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"?|[\[\]{}]', re.DOTALL)


class _Refused(Exception):
    """Raised inside a json.loads hook; never a ValueError, so it can't be
    mistaken for a syntax error."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _no_duplicate_names(pairs: list) -> dict:
    # Names are compared decoded, so "a" and "a" collide.
    names = [name for name, _ in pairs]
    if len(set(names)) != len(names):
        raise _Refused("parse.duplicate_member")
    return dict(pairs)


def _refuse_constant(_token: str):
    raise _Refused("parse.non_finite_number")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise _Refused("parse.non_finite_number")
    return value


def _int(token: str) -> int:
    try:
        return int(token)
    except ValueError:  # Python's integer string conversion digit limit
        raise _Refused("parse.integer_digit_limit") from None


def nesting_depth_exceeds(text: str, limit: int = MAX_DEPTH) -> bool:
    """True if objects and arrays nest deeper than `limit` (the top-level
    container is depth 1). Linear, even for unterminated strings; never
    recurses."""
    depth = 0
    for match in _DEPTH_TOKEN.finditer(text):
        token = match.group()
        if token in "[{":
            depth += 1
            if depth > limit:
                return True
        elif token in "]}":
            depth -= 1
    return False


def decode_json(raw: bytes, *, max_bytes: int):
    """Decode one JSON document from received bytes, or raise AcsError."""
    if type(raw) is not bytes:
        raise TypeError("raw must be bytes")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive int")
    if len(raw) > max_bytes:
        raise AcsError("parse.too_large")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise AcsError("parse.invalid_utf8") from None
    if text.startswith("\ufeff"):  # an escape: a literal U+FEFF is invisible
        raise AcsError("parse.byte_order_mark")
    if nesting_depth_exceeds(text):
        raise AcsError("parse.too_deep")
    try:
        return json.loads(
            text,
            strict=True,
            object_pairs_hook=_no_duplicate_names,
            parse_constant=_refuse_constant,
            parse_float=_finite_float,
            parse_int=_int,
        )
    except _Refused as exc:
        raise AcsError(exc.reason) from None
    except RecursionError:
        raise AcsError("parse.too_deep") from None
    except ValueError:
        raise AcsError("parse.invalid_json") from None
