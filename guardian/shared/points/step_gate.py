# component: shared_points
# role: step_gate_contract
# consumes: guardian/shared/plugins/compatibility.py, guardian/shared/plugins/declaration.py,
#           guardian/shared/plugins/health.py
# produces: StepGateDenied, StepGateUnavailable, StepGateConfigError, WriteDescriptor,
#           HOP_WRITES, turn_writes, TurnHandle, StepGate, STEP_GATE_SPEC
# db_role: none

"""The step-gate point (roadmap S2-04; S1-03b §3 to §8, R-0.1 to R-0.4;
CT-31, CT-52, CT-53).

A gate opens one turn as a scoped block and yields its turn handle (G-1 to
G-4). The caller calls each guarded step before the effect it guards and
uses only the decided value it returns (G-7 to G-9), in this order (§5):
user_message, read_memory, search, worker, respond, authorize_writes,
memory_records, finish. The handle exposes the turn's decided values as
read-only attributes: query (after search), memory_context (after
read_memory, updated by respond) and worker_query (after worker) (G-10).
A gate's replay re-delivers a persisted turn through a core read(cursor)
callable (RP-4), and its health() reports start-up health only, never
enforcement (H-1, H-9).

The three core outcomes (§7.1, E-3, E-4): StepGateDenied (a decision of no;
a PermissionError, so the API boundary answers 403), StepGateUnavailable (no
usable decision; not a PermissionError; 503) and StepGateConfigError (the
gate's own configuration, or a contract misuse such as a step after the turn
ended, G-5; an unavailable). Each carries reason, a fixed code, and method,
the step; the message names only the reason. A plug-in's subclass passes its
own fixed message (E-1: the gateway's messages stay as they are).

Write descriptors (G-14): the core describes each persistence write of the
turn in plain terms (operation, store, scope, hop, tool, the result count
and the step it derives from). A plug-in maps each one to its own resource
names and lineage; turn_writes() gives today's two writes per hop.

The gateway's plug-in (acs_client) implements this point at S2-04a (CT-52);
routing the query path through it is S2-11's."""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from guardian.shared.plugins.compatibility import PointSpec
from guardian.shared.plugins.declaration import PluginPoint, Tier
from guardian.shared.plugins.health import HealthResult

STEP_GATE_API_VERSION = 1
TURN = "turn"
REPLAY = "replay"


def _rebuild(cls: type, message: str, state: dict) -> BaseException:
    """Unpickle a refusal without calling its __init__, so a subclass's own
    signature and fixed message survive (S2-04 review #2, J)."""
    exc = cls.__new__(cls)
    exc.args = (message,)
    exc.__dict__.update(state)
    return exc


class _Refusal:
    """Pickling and copying keep the type, reason, method and message."""

    def __reduce__(self):
        return _rebuild, (type(self), str(self), dict(self.__dict__))


class StepGateDenied(_Refusal, PermissionError):
    """The gate decided no; the step didn't run (403)."""

    def __init__(self, reason: str, *, method: str = "", message: str | None = None):
        super().__init__(message or f"step denied by the step gate ({reason})")
        self.reason = reason
        self.method = method


class StepGateUnavailable(_Refusal, Exception):
    """No usable decision; the step didn't run (503). Not a PermissionError."""

    def __init__(self, reason: str, *, method: str = "", message: str | None = None):
        super().__init__(message or f"no usable step-gate decision ({reason})")
        self.reason = reason
        self.method = method


class StepGateConfigError(StepGateUnavailable):
    """The gate's own configuration is unusable, or the caller misused the
    contract (G-5): no gated turn can proceed."""


@dataclass(frozen=True)
class WriteDescriptor:
    """One persistence write of a turn, before the plug-in names it (G-14)."""

    operation: str  # trajectory.append or records.append
    store: str
    scope: str
    hop: int
    tool: str
    results: int
    derived_from: str  # the step whose decided values the write records


# (operation, store, scope) for each hop: the trajectory and the data-proxy record.
HOP_WRITES = (
    ("trajectory.append", "atdp_trajectory", "session"),
    ("records.append", "data_proxy_records", "user"),
)


def turn_writes(results: Sequence, answer: object) -> tuple[WriteDescriptor, ...]:
    """The turn's writes: the retrieval hop's, then the worker hop's when there
    is an answer. Each hop's write derives from its step (search, worker)."""
    hops = [(0, "text_search", "search")]
    if answer is not None:
        hops.append((1, "summarize", "worker"))
    return tuple(
        WriteDescriptor(operation, store, scope, hop, tool, len(results), step)
        for hop, tool, step in hops
        for operation, store, scope in HOP_WRITES
    )


@runtime_checkable
class TurnHandle(Protocol):
    """One open turn's guarded steps (§5) and decided values (G-10)."""

    @property
    def query(self) -> str | None: ...

    @property
    def memory_context(self) -> str: ...

    @property
    def worker_query(self) -> str | None: ...

    def user_message(self, query: str) -> str: ...

    def read_memory(self, read: Callable[[], tuple[Any, str]]) -> tuple[Any, str]: ...

    def search(self, query: str, run: Callable[[str], list]) -> list: ...

    def worker(self, query: str, results: list, run: Callable[[str], Any]) -> Any: ...

    def respond(self, results: list, answer: Any) -> tuple[list, Any]: ...

    def authorize_writes(self, writes: Sequence[WriteDescriptor]) -> None: ...

    def memory_records(self, by_user: list, by_agent: list) -> list: ...

    def finish(self) -> None: ...


@runtime_checkable
class StepGate(Protocol):
    """The step-gate point's interface, API version 1 (R-0.2)."""

    def open_turn(
        self,
        *,
        tenant_id: str,
        user_id: str,
        hera_session_id: str,
        authenticated: bool,
        permitted_tools: Sequence[str],
        worker: bool,
        cancel: Any = None,
        replay: bool = False,
    ) -> AbstractContextManager[TurnHandle]: ...

    def replay(
        self,
        *,
        tenant_id: str,
        user_id: str,
        hera_session_id: str,
        cursor: str,
        read: Callable[[str], list | None],
    ) -> list: ...

    def health(self) -> HealthResult: ...


STEP_GATE_SPEC = PointSpec(
    PluginPoint.STEP_GATE,
    StepGate,
    STEP_GATE_API_VERSION,
    frozenset({STEP_GATE_API_VERSION}),
    frozenset({TURN, REPLAY}),
    frozenset(),
    permitted_tiers=frozenset({Tier.PROFESSIONAL, Tier.ENTERPRISE}),
)
