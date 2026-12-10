# component: shared_acs
# role: acs_ijson_value_domain
# consumes: decoded_json_values
# produces: check_domain, MAX_SAFE_INTEGER
# db_role: none

"""HERA's value domain for ACS documents (T02 spec §3 P6 and §4).

One walk serves both directions: values parsed from received bytes, and
values HERA builds before they are canonicalised. Rules:
- exact types only: dict, list, str, int, float, bool, None. Subclasses,
  tuples, bytes, Decimal, sets and everything else are refused (OI-18);
- object member names are str;
- integers within +/-(2^53 - 1) (T02-2); bool is never treated as an integer;
- floats finite and within the same +/-(2^53 - 1): one numeric domain
  (OI-4), since every double of magnitude 2^53 or more is integral and would
  canonicalise to the same bytes as a refused integer;
- no lone surrogate (U+D800 to U+DFFF) in any string or member name;
- nesting at most 64 (the top-level container is depth 1);
- no container reached twice: a shared sub-object (a DAG built in code) would
  make the walk visit every path, exponential in depth, and a self-reference
  is the same case. Parsed JSON never shares containers.

The walk is iterative. A failure raises AcsError("domain.<rule>", path=...),
which callers relabel by location."""

import math
import re

from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.strict_json import MAX_DEPTH

MAX_SAFE_INTEGER = 2**53 - 1

_SURROGATE = re.compile("[\ud800-\udfff]")
_SCALARS = (str, int, float, bool, type(None))


def _check_scalar(value, path: tuple) -> None:
    kind = type(value)
    if kind is str:
        if _SURROGATE.search(value):
            raise AcsError("domain.lone_surrogate", path=path)
    elif kind is int:
        if not -MAX_SAFE_INTEGER <= value <= MAX_SAFE_INTEGER:
            raise AcsError("domain.integer_range", path=path)
    elif kind is float:
        if not math.isfinite(value):
            raise AcsError("domain.float_non_finite", path=path)
        if not -MAX_SAFE_INTEGER <= value <= MAX_SAFE_INTEGER:
            raise AcsError("domain.float_range", path=path)


def check_domain(value) -> None:
    """Raise AcsError("domain.*") if `value` is outside HERA's ACS domain."""
    stack = [(value, (), 1)]
    seen = set()  # ids of the containers walked; `value` keeps them alive
    while stack:
        node, path, depth = stack.pop()
        kind = type(node)
        if kind is dict or kind is list:
            if id(node) in seen:
                raise AcsError("domain.shared_container", path=path)
            seen.add(id(node))
            if depth > MAX_DEPTH:
                raise AcsError("domain.too_deep", path=path)
            if kind is dict:
                for name, child in node.items():
                    if type(name) is not str:
                        raise AcsError("domain.member_name_type", path=path)
                    if _SURROGATE.search(name):
                        raise AcsError("domain.lone_surrogate", path=path + (name,))
                    stack.append((child, path + (name,), depth + 1))
            else:
                for index, child in enumerate(node):
                    stack.append((child, path + (index,), depth + 1))
        elif kind in _SCALARS:
            _check_scalar(node, path)
        else:
            raise AcsError("domain.type", path=path)
