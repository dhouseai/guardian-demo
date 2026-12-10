# component: shared_acs
# role: acs_context_entry_hash_chain
# consumes: context_entries
# produces: compute_entry_hash, verify_chain
# db_role: none

"""ContextEntry `entry_hash` and chain recomputation (T02 spec §9; pinned
§8.2, spec.md:223-231, and context-entry.json; C-32).

entry_hash = lowercase hex SHA-256 of (the UTF-8 RFC 8785 form of the entry
with entry_hash and previous_hash removed, every other member kept) followed
by the raw 32 bytes of previous_hash (nothing for a first entry).

Whether an entry is first is its position in the session's chain, which no
member records, so the chain owner (T04) passes it. A first entry must have
previous_hash null or absent (OI-16); any other entry must have one, in the
exact lowercase 64-hex form. Storage, sealing and chain_hash publication are
T04's; request_hash is not computed here (OI-20)."""

import hashlib
import re
from typing import Sequence

from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.errors import AcsError

_HASH = re.compile(r"[0-9a-f]{64}", re.ASCII)
_EXCLUDED = ("entry_hash", "previous_hash")


def _is_hash(value) -> bool:
    return type(value) is str and _HASH.fullmatch(value) is not None


def compute_entry_hash(entry: dict, *, first_in_session: bool) -> str:
    if type(first_in_session) is not bool:
        raise TypeError("first_in_session must be a bool")
    if type(entry) is not dict:
        raise AcsError("chain.malformed_entry")
    previous = entry.get("previous_hash")
    if first_in_session:
        if previous is not None:
            raise AcsError("chain.unexpected_predecessor")
        tail = b""
    else:
        if previous is None:
            raise AcsError("chain.missing_predecessor")
        if not _is_hash(previous):
            raise AcsError("chain.previous_hash_format")
        tail = bytes.fromhex(previous)
    content = {name: value for name, value in entry.items() if name not in _EXCLUDED}
    try:
        content_bytes = canonicalize(content)
    except AcsError:
        raise AcsError("chain.canonicalisation_failed") from None
    return hashlib.sha256(content_bytes + tail).hexdigest()


def verify_chain(entries: Sequence[dict]) -> str | None:
    """Recompute a session's chain in order; return its head entry_hash (None
    for no entries) or raise AcsError("chain.*")."""
    head = None
    for index, entry in enumerate(entries):
        expected = compute_entry_hash(entry, first_in_session=index == 0)
        if not _is_hash(entry.get("entry_hash")):
            raise AcsError("chain.entry_hash_format")
        if index and entry["previous_hash"] != head:
            raise AcsError("chain.predecessor_mismatch")
        if entry["entry_hash"] != expected:
            raise AcsError("chain.entry_hash_mismatch")
        head = entry["entry_hash"]
    return head
