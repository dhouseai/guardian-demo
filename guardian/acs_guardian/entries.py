# component: acs_guardian
# role: acs_guardian_context_entry_construction
# consumes: guardian/shared/acs/canonical.py
# produces: request_hash, provenance_objects, provenance_summary, build_entry
# db_role: none

"""ContextEntry content for one admitted step (F16-T04 with ACS-Audit, T16;
pinned §8.1, context-entry.json; conformance.md "ACS-Audit").

Every entry carries the required `entry_id`, `step_id` (the request_id, as
the schema says it SHOULD), `step_type` (the method) and, from the store,
`previous_hash` and `entry_hash`. ACS-Audit is applicable (the user's F16
brief), so every entry also carries:
- `request_hash`: lowercase hex SHA-256 of the RFC 8785 form of the
  request's `params` **with `params.signature` removed**. OI-20 (whether the
  "params object" includes the signature) is settled that way: §10's signed
  input excludes the signature too, a key-dependent MAC value adds nothing
  the envelope signature doesn't already bind, and the hash stays
  reproducible from the request content alone. It is computed in memory from
  the received params; the Guardian stores only the hash, never the
  (possibly secret-bearing) content;
- `timestamp`: when the Guardian wrote the entry (RFC 3339, UTC, ms);
- `provenance_summary`: the entry-level origin aggregate of every Provenance
  object in the payload (§8.3): origins_seen, entry_count,
  entry_count_by_origin, earliest_step_id_by_origin (this step) and
  max_lineage_depth from the session's lineage graph."""

import hashlib
from typing import Callable, Iterator, Optional

from guardian.shared.acs.canonical import canonicalize

_PROVENANCE_KEYS = ("provenance", "registration_provenance", "parser_provenance")


def request_hash(params: dict) -> str:
    content = {name: value for name, value in params.items() if name != "signature"}
    return hashlib.sha256(canonicalize(content)).hexdigest()


def provenance_objects(value) -> Iterator[dict]:
    """Every Provenance object in a payload, depth first, in document order."""
    if type(value) is dict:
        for name, member in value.items():
            if name in _PROVENANCE_KEYS and type(member) is dict and "provenance_id" in member:
                yield member
            else:
                yield from provenance_objects(member)
    elif type(value) is list:
        for item in value:
            yield from provenance_objects(item)


def provenance_summary(objects: list, step_id: str,
                       depth_of: Callable[[str], int]) -> Optional[dict]:
    if not objects:
        return None
    counts: dict[str, int] = {}
    for item in objects:
        counts[item["origin"]] = counts.get(item["origin"], 0) + 1
    origins = sorted(counts)
    return {
        "origins_seen": origins,
        "entry_count": len(objects),
        "entry_count_by_origin": counts,
        "earliest_step_id_by_origin": {origin: step_id for origin in origins},
        "max_lineage_depth": max(depth_of(item["provenance_id"]) for item in objects),
    }


def build_entry(*, seq: int, params: dict, method: str, timestamp: str,
                summary: Optional[dict], previous_hash: Optional[str]) -> dict:
    entry = {
        "entry_id": f"e-{seq}",
        "step_id": params["request_id"].lower(),
        "step_type": method,
        "request_hash": request_hash(params),
        "timestamp": timestamp,
    }
    if summary is not None:
        entry["provenance_summary"] = summary
    if previous_hash is not None:
        entry["previous_hash"] = previous_hash
    return entry
