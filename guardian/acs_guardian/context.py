# component: acs_guardian
# role: acs_guardian_session_context_state
# consumes: none
# produces: SessionContext, ProvenanceGraph, ProvenanceFault, TRUSTED_ORIGINS
# db_role: none

"""The Guardian's per-session state beside the chain (pinned §8: SessionContext
is implementation-defined; its wire-visible commitment is the chain head).

`SessionContext` holds what policy reads: the tenant bound at the handshake,
the identity and Intent fixed at sessionStart (C-34: never changed after),
the session's canonical AgBOM (Inspect), the open turn (C-21), the turn's
authorised tool requests (ingestion gates), the DEFER count (§6: bounded per
session) and the chain head. It lives in memory; a Guardian restart ends the
session (AD-4), so nothing here needs to survive one.

`ProvenanceGraph` is the session's lineage (§7): each provenance_id with its
origin, source_id and derived_from, as first seen. A Guardian derives trust
in policy from origin (§7.1, the v0.1 default; nothing is put on the wire)
with the §7.2 default mapping: user_input and system are trusted; tool_output,
retrieved, a2a_inbound and external untrusted; agent_generated takes the
minimum of its lineage (monotonicity), and with no lineage it is untrusted.
`check` refuses a payload whose provenance contradicts the graph: an id
reused with other facts (forged or inconsistent), or a derived_from naming an
id the session hasn't seen (dangling lineage). `add` records only what an
allowed step brought in, so denied data never becomes lineage."""

import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

TRUSTED_ORIGINS = frozenset({"user_input", "system"})


class ProvenanceFault(Exception):
    def __init__(self, code: str, provenance_id: str):
        super().__init__(code)
        self.code = code
        self.provenance_id = provenance_id


@dataclass(frozen=True)
class _Node:
    origin: str
    source_id: Optional[str]
    derived_from: tuple
    trusted: bool
    depth: int


def _facts(item: dict) -> tuple:
    return item["origin"], item.get("source_id"), tuple(item.get("derived_from", ()))


class ProvenanceGraph:
    def __init__(self):
        self._nodes: dict[str, _Node] = {}

    def _node(self, item: dict, pending: dict) -> _Node:
        origin, source_id, derived = _facts(item)
        parents = [pending.get(pid) or self._nodes.get(pid) for pid in derived]
        if origin in TRUSTED_ORIGINS:
            trusted = True
        elif origin == "agent_generated":
            trusted = bool(parents) and all(parent.trusted for parent in parents)
        else:
            trusted = False
        depth = 1 + max((parent.depth for parent in parents), default=-1) if parents else 0
        return _Node(origin, source_id, derived, trusted, depth)

    def check(self, items: Iterable[dict]) -> dict:
        """The new nodes the items would add (by id), or ProvenanceFault."""
        pending: dict[str, _Node] = {}
        for item in items:
            pid = item["provenance_id"]
            known = pending.get(pid) or self._nodes.get(pid)
            if known is not None:
                if (known.origin, known.source_id, known.derived_from) != _facts(item):
                    raise ProvenanceFault("provenance_inconsistent", pid)
                continue
            for parent in item.get("derived_from", ()):
                if parent == pid or (parent not in pending and parent not in self._nodes):
                    raise ProvenanceFault("provenance_dangling", pid)
            pending[pid] = self._node(item, pending)
        return pending

    def add(self, pending: dict) -> None:
        self._nodes.update(pending)

    def trusted(self, pid: str, pending: Optional[dict] = None) -> bool:
        node = (pending or {}).get(pid) or self._nodes.get(pid)
        return node is not None and node.trusted

    def depth(self, pid: str, pending: Optional[dict] = None) -> int:
        node = (pending or {}).get(pid) or self._nodes.get(pid)
        return 0 if node is None else node.depth


@dataclass
class SessionContext:
    session_id: str
    tenant_id: str
    key_id: str
    started: bool = False
    user_id: Optional[str] = None
    hera_session_id: Optional[str] = None
    authenticated: bool = False
    intent: frozenset = frozenset()
    agbom: Optional[dict] = None
    open_turn: Optional[str] = None
    authorised: dict = field(default_factory=dict)
    defers: int = 0
    head: Optional[str] = None
    graph: ProvenanceGraph = field(default_factory=ProvenanceGraph)
    last_seen: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        self.last_seen = time.monotonic()
