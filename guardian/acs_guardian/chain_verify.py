# component: acs_guardian
# role: acs_guardian_chain_and_published_head_verification
# consumes: guardian/acs_guardian/store.py, guardian/acs_guardian/store_reader.py,
#           guardian/shared/acs/chain.py
# produces: verify_session_chain, check_published_heads
# db_role: sqlite_read_only

"""Offline audit of a session's chain (C-32, C-33, §8.6; ACS-Audit).

`verify_session_chain` recomputes every stored entry's entry_hash from its
content and its predecessor (T02 `verify_chain`, §8.2) and checks that the
recomputed head is the head the store recorded, and that each entry carries
a request_hash (ACS-Audit MUST) and a timestamp (SHOULD, populated).

`check_published_heads` is the observer's half of §8.6: every chain_hash the
client saw on a signed response (HERA's audit record keeps them) must be an
entry_hash of the recomputed chain, in the order published. A head the chain
doesn't contain means the chain was rewritten after the fact; a reordering
means the same. Under the HMAC baseline this is tamper-evidence for a
key-holder, not non-repudiation (ACS-Crypto is excluded: no such claim)."""

from typing import Iterable, Union

from guardian.acs_guardian.store import ChainStore
from guardian.acs_guardian.store_reader import StoreReader
from guardian.shared.acs.chain import verify_chain
from guardian.shared.acs.errors import AcsError


def verify_session_chain(store: Union[ChainStore, StoreReader], tenant_id: str,
                         session_id: str) -> dict:
    session = store.session(tenant_id, session_id)
    if session is None:
        return {"ok": False, "reason": "no such session"}
    entries = store.entries(tenant_id, session_id)
    try:
        head = verify_chain(entries)
    except AcsError as exc:
        return {"ok": False, "reason": exc.reason, "entries": len(entries)}
    if head != session["head"] or len(entries) != session["entry_count"]:
        return {"ok": False, "reason": "stored head disagrees with the recomputed chain"}
    for entry in entries:
        if "request_hash" not in entry or "timestamp" not in entry:
            return {"ok": False, "reason": "an entry lacks request_hash or timestamp"}
    return {"ok": True, "head": head, "entries": len(entries), "status": session["status"],
            "hashes": [entry["entry_hash"] for entry in entries]}


def check_published_heads(chain_hashes: list, published: Iterable[str]) -> dict:
    heads = list(published)
    position = 0
    for count, head in enumerate(heads):
        try:
            position = chain_hashes.index(head, position) + 1
        except ValueError:
            return {"ok": False, "reason": "a published head is not in the chain, or out of "
                    "order", "checked": count}
    return {"ok": True, "checked": len(heads)}
