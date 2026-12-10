# component: shared_acs_client
# role: acs_client_step_gate_plugin
# consumes: guardian/shared/acs_client (guard, errors), guardian/shared/points/step_gate.py,
#           guardian/shared/plugins (declaration, health), guardian/shared/request_cancel.py
# produces: AcsStepGate, AcsTurn, plugin, INTERNAL_ERROR
# db_role: none

"""The gateway's step-gate plug-in (roadmap S2-04a; S1-03b; CT-52 to CT-55).

`plugin` implements the core StepGate point over the guarded turn:
`open_turn` opens guarded_turn and yields an AcsTurn, `replay` re-delivers a
persisted turn in its own ACS session through the core's read(cursor)
callable, called only once the Guardian allows the read (RP-1 to RP-4), and
`health` is check_acs_configuration as a HealthResult: it sends nothing
(H-1, H-11, AC-10). Its declaration is step_gate "acs", API version 1, for
Professional and Enterprise, with the turn and replay capabilities (CT-44).
Its entry point comes with hera-gateway's metadata (S1-05 EP-5, S2-21/S2-22).

E-2 (CT-55): an unexpected exception inside the plug-in's open_turn, a
handle step, replay or health surfaces as
GuardUnavailable("step_gate_internal_error", method=<operation>), chained to
the original, which is logged by type only. The three core outcomes,
cancellations and exceptions raised by the core's own effect callables pass
unchanged. A handle step that fails this way aborts the turn first, as
guarded_turn does for any error, and that error stays the turn's outcome:
a finish after it (the core's, or open_turn's on a clean exit) raises it
again rather than G-5's step_after_turn_end. guarded_turn and guarded_replay keep
today's behaviour for query_pipeline until S2-11 routes it through here."""

import logging
import sys
from contextlib import contextmanager

from guardian.shared.acs_client.errors import GuardConfigError, GuardUnavailable
from guardian.shared.acs_client.guard import check_acs_configuration, guarded_turn, replay_turn
from guardian.shared.plugins.declaration import PluginDeclaration, PluginPoint, Tier
from guardian.shared.plugins.health import HealthResult
from guardian.shared.points.step_gate import (
    REPLAY,
    STEP_GATE_API_VERSION,
    TURN,
    StepGateDenied,
    StepGateUnavailable,
)
from guardian.shared.request_cancel import RequestCancelled

logger = logging.getLogger(__name__)

INTERNAL_ERROR = "step_gate_internal_error"
_PASS = (StepGateDenied, StepGateUnavailable, RequestCancelled)


def _tracked(effect, raised: list):
    """effect, noting what it raises so E-2 passes that on unchanged."""

    def run(*args):
        try:
            return effect(*args)
        except Exception as exc:
            raised.append(exc)
            raise

    return run


def _call(method: str, operation, *args, raised: list = (), on_internal=None):
    try:
        return operation(*args)
    except _PASS:
        raise
    except Exception as exc:
        if any(exc is seen for seen in raised):
            raise
        logger.warning("step gate (acs): %s raised %s", method, type(exc).__name__)
        if on_internal is not None:
            on_internal(exc)
        raise GuardUnavailable(INTERNAL_ERROR, method=method) from exc


class AcsTurn:
    """The TurnHandle over one TurnGuard (G-1 to G-17)."""

    def __init__(self, guard) -> None:
        self._guard = guard
        self._raised: list = []
        self._failed = None  # (method, cause) of a step's internal error

    @property
    def query(self) -> str | None:
        return self._guard.query

    @property
    def memory_context(self) -> str:
        return self._guard.memory_context

    @property
    def worker_query(self) -> str | None:
        return self._guard.worker_query

    def _step(self, method: str, operation, *args):
        return _call(
            method,
            operation,
            *args,
            raised=self._raised,
            on_internal=lambda exc: self._fail(method, exc),
        )

    def _fail(self, method: str, exc: Exception) -> None:
        self._failed = method, exc
        self._guard.abort(exc)

    def _raise_failure(self) -> None:
        if self._failed is not None:
            method, cause = self._failed
            raise GuardUnavailable(INTERNAL_ERROR, method=method) from cause

    def _effect(self, effect):
        return _tracked(effect, self._raised)

    def user_message(self, query: str) -> str:
        return self._step("user_message", self._guard.user_message, query)

    def read_memory(self, read):
        return self._step("read_memory", self._guard.read_memory, self._effect(read))

    def search(self, query: str, run) -> list:
        return self._step("search", self._guard.search, query, self._effect(run))

    def worker(self, query: str, results: list, run):
        return self._step("worker", self._guard.worker, query, results, self._effect(run))

    def respond(self, results: list, answer):
        return self._step("respond", self._guard.respond, results, answer)

    def authorize_writes(self, writes) -> None:
        return self._step("authorize_writes", self._guard.authorize_writes, writes)

    def memory_records(self, by_user: list, by_agent: list) -> list:
        return self._step("memory_records", self._guard.memory_records, by_user, by_agent)

    def finish(self) -> None:
        self._raise_failure()
        return self._step("finish", self._guard.finish)


class AcsStepGate:
    """The step gate through the ACS Guardian (Professional and Enterprise)."""

    hera_plugin = PluginDeclaration(
        PluginPoint.STEP_GATE,
        "acs",
        STEP_GATE_API_VERSION,
        frozenset({Tier.PROFESSIONAL, Tier.ENTERPRISE}),
        frozenset({TURN, REPLAY}),
    )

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
        turn = guarded_turn(
            tenant_id=tenant_id,
            user_id=user_id,
            hera_session_id=hera_session_id,
            authenticated=authenticated,
            permitted_tools=permitted_tools,
            worker=worker,
            cancel=cancel,
            replay=replay,
        )
        handle = AcsTurn(_call("open_turn", turn.__enter__))
        try:
            yield handle
        except BaseException:
            turn.__exit__(*sys.exc_info())  # aborts, and the exception goes on unchanged
            raise
        try:
            handle._raise_failure()  # the core went on after a step's internal error
        except GuardUnavailable:
            turn.__exit__(*sys.exc_info())  # already aborted: closes guarded_turn only
            raise
        _call("finish", turn.__exit__, None, None, None)

    def replay(
        self, *, tenant_id: str, user_id: str, hera_session_id: str, cursor: str, read
    ) -> list:
        raised: list = []
        return _call(
            "replay",
            lambda: replay_turn(
                tenant_id=tenant_id,
                user_id=user_id,
                hera_session_id=hera_session_id,
                cursor=cursor,
                read=_tracked(read, raised),
            ),
            raised=raised,
        )

    def health(self) -> HealthResult:
        return _call("health", _health)


def _health() -> HealthResult:
    try:
        check_acs_configuration()
    except GuardConfigError as exc:
        return HealthResult(False, exc.reason)
    return HealthResult(True)


plugin = AcsStepGate()
