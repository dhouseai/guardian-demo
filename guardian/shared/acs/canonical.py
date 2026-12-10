# component: shared_acs
# role: acs_rfc8785_canonicalisation_wrapper
# consumes: rfc8785==0.1.4
# produces: canonicalize
# db_role: none

"""RFC 8785 (JCS) canonical bytes, the only HERA module that calls `rfc8785`
(AD-8, decomposition §I.12, §I.14; T02 spec §4).

canonicalize() checks HERA's value domain first (domain.py), so the library
only ever sees values inside it. The library's own failure paths stay
covered as a backstop, each mapped to the single CanonicalisationError type
with the origin kept in the reason (never on the wire):
- rfc8785.IntegerDomainError / FloatDomainError / CanonicalizationError;
- UnicodeEncodeError (a lone surrogate in a member name escapes the
  library's own handling, §I.14);
- RecursionError (its serialiser recurses);
- any other ValueError.
json.dumps is never used for signed or hashed input."""

import rfc8785

from guardian.shared.acs.domain import check_domain
from guardian.shared.acs.errors import AcsError, CanonicalisationError

_LIBRARY_ERRORS = (
    (rfc8785.IntegerDomainError, "canon.lib_integer_domain_error"),
    (rfc8785.FloatDomainError, "canon.lib_float_domain_error"),
    (rfc8785.CanonicalizationError, "canon.lib_canonicalization_error"),
    (UnicodeEncodeError, "canon.lib_unicode_encode_error"),
    (RecursionError, "canon.lib_recursion_error"),
    (ValueError, "canon.lib_value_error"),
)


def canonicalize(value) -> bytes:
    """The RFC 8785 UTF-8 bytes of `value`, or CanonicalisationError."""
    try:
        check_domain(value)
    except AcsError as exc:
        rule = exc.reason.removeprefix("domain.")
        raise CanonicalisationError(f"canon.{rule}", path=exc.path) from None
    return _jcs_bytes(value)


def _jcs_bytes(value) -> bytes:
    """The library call alone, with its failures mapped. Private: production
    code goes through canonicalize(). The external-vector tests also call it
    for the vectors HERA's stricter domain refuses (OI-4)."""
    try:
        return rfc8785.dumps(value)
    except (ValueError, RecursionError) as exc:
        for kind, reason in _LIBRARY_ERRORS:
            if isinstance(exc, kind):
                raise CanonicalisationError(reason) from None
        raise  # unreachable: ValueError is the last entry
