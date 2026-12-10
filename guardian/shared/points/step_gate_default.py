# component: shared_points
# role: step_gate_log_only_default
# consumes: guardian/shared/points/step_gate.py, guardian/shared/plugins/health.py
# produces: LogOnlyStepGate, LogOnlyTurn
# db_role: none

"""The step gate's log-only core default, Community only (roadmap S2-04;
S1-03b G-4, G-5, G-7, G-10, G-12, G-13, RP-8, H-4; S1-03a §7.1, CM-1).

Every step is allowed: each effect callable is called exactly once, and each
input comes back unchanged as the decided value (G-13). memory_records
returns both groups; authorize_writes accepts the descriptors and returns
None. Nothing is refused for policy reasons, because Community has no
Guardian. A step after the turn finished or aborted raises
StepGateConfigError and its effect isn't called (G-5); finish is quiet
after finish and raises after an abort, as TurnGuard.finish does (CT-54).
Once the turn's cancel token is cancelled (before its commit), every step
raises RequestCancelled and its effect isn't called (G-17), as today's
guarded steps do; a step whose effect ran while the token was cancelled
raises it too, before its value is used (read_memory, search, worker:
today's post-effect decision).

open_turn() finishes the turn on a clean exit if the caller hasn't, and on
any exception marks it aborted and re-raises the original exception (G-4).
replay() calls the core's read(cursor) once and returns its result, or []
(RP-8). health() is always healthy (H-4).

The log carries each step's name and outcome at DEBUG, never its content: no
query, memory text, result, answer, record or cursor (G-13), and no
identifiers.

At Professional and above this default never runs in place of a missing or
failed plug-in: start-up refuses (S2-03b) and the query path fails closed
(S2-11, CT-51)."""

import logging
from collections.abc import Callable, Sequence
from contextlib import contextmanager

from guardian.shared.plugins.health import HealthResult
from guardian.shared.points.step_gate import StepGateConfigError, WriteDescriptor

logger = logging.getLogger(__name__)

_OPEN, _FINISHED, _ABORTED = "open", "finished", "aborted"


class LogOnlyTurn:
    """One Community turn: every step passes through (G-13)."""

    def __init__(self, cancel=None) -> None:
        self._cancel = cancel
        self._state = _OPEN
        self._query: str | None = None
        self._memory_context = ""
        self._worker_query: str | None = None

    @property
    def query(self) -> str | None:
        return self._query

    @property
    def memory_context(self) -> str:
        return self._memory_context

    @property
    def worker_query(self) -> str | None:
        return self._worker_query

    def _step(self, name: str) -> None:
        if self._state != _OPEN:
            logger.debug("step gate (log-only): %s refused, turn %s", name, self._state)
            raise StepGateConfigError("step_after_turn_end", method=name)
        self._raise_if_cancelled(name)
        logger.debug("step gate (log-only): %s allowed", name)

    def _raise_if_cancelled(self, name: str) -> None:
        if self._cancel is not None and self._cancel.cancelled:
            logger.debug("step gate (log-only): %s cancelled", name)
            self._cancel.raise_if_cancelled()

    def user_message(self, query: str) -> str:
        self._step("user_message")
        return query

    def read_memory(self, read: Callable):
        self._step("read_memory")
        engine, text = read()
        self._raise_if_cancelled("read_memory")
        self._memory_context = text
        return engine, text

    def search(self, query: str, run: Callable) -> list:
        self._step("search")
        self._query = query
        results = run(query)
        self._raise_if_cancelled("search")
        return results

    def worker(self, query: str, results: list, run: Callable):
        self._step("worker")
        self._worker_query = query
        answer = run(query)
        self._raise_if_cancelled("worker")
        return answer

    def respond(self, results: list, answer):
        self._step("respond")
        return results, answer

    def authorize_writes(self, writes: Sequence[WriteDescriptor]) -> None:
        self._step("authorize_writes")

    def memory_records(self, by_user: list, by_agent: list) -> list:
        self._step("memory_records")
        return [*by_user, *by_agent]

    def finish(self) -> None:
        if self._state == _FINISHED:
            return
        self._step("finish")
        self._state = _FINISHED

    def _abort(self) -> None:
        if self._state == _OPEN:
            self._state = _ABORTED
            logger.debug("step gate (log-only): turn aborted")


class LogOnlyStepGate:
    """The core default gate (Community). Not a plug-in: it carries no
    declaration and is never discovered."""

    @contextmanager
    def open_turn(
        self,
        *,
        tenant_id: str,
        user_id: str,
        hera_session_id: str,
        authenticated: bool,
        permitted_tools,
        worker: bool,
        cancel=None,
        replay: bool = False,
    ):
        turn = LogOnlyTurn(cancel)
        logger.debug("step gate (log-only): turn opened")
        try:
            yield turn
            turn.finish()
        except BaseException:
            turn._abort()
            raise

    def replay(
        self, *, tenant_id: str, user_id: str, hera_session_id: str, cursor: str, read: Callable
    ) -> list:
        logger.debug("step gate (log-only): replay allowed")
        return read(cursor) or []

    def health(self) -> HealthResult:
        return HealthResult(True)
