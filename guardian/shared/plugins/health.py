# component: shared_plugins
# role: plugin_health_check
# consumes: none
# produces: HEALTH_CHECK_BOUND_MS, HealthResult, HealthOutcome, HealthDetail,
#           HealthCheck, NOT_RUN, run_health_check
# db_role: none

"""The start-up health check (roadmap S2-03; S1-03a §5 H-1, H-2, H-6 to H-9;
CT-45).

A plug-in's health() takes no arguments and returns a HealthResult (H-1, H-2).
HealthResult isn't validated on construction: the runner classifies a result
that breaks its rules as health_result_invalid. Its reason is a code
([a-z][a-z0-9_]*), never free text, so it can't carry a secret (S-4, O-4).

run_health_check() calls health() once, in a daemon thread joined for at most
the bound. There is no retry (CT-45; R-3). The outcome is:
- healthy, or unhealthy with the plug-in's reason (H-6);
- unable_to_report (H-6, H-7), with one detail: health_check_raised (the
  exception's type is kept, never its text), health_result_invalid, or
  health_check_timeout. A thread still running at the bound is abandoned,
  never awaited and never treated as healthy (H-8); being a daemon, it
  doesn't hold up process exit.
unable_to_report is never healthy. NOT_RUN records a check that was skipped
because the plug-in wasn't compatible (H-4).

HEALTH_CHECK_BOUND_MS is one host-wide constant, never set by a plug-in
(CT-45: 2,000 ms, frozen 2026-10-27; the slowest measured call on WSL2 was
0.297 ms against the 200 ms acceptance). Linux and AWS are re-checked in
Stage 5.
"""

import re
import threading
from dataclasses import dataclass
from enum import StrEnum

HEALTH_CHECK_BOUND_MS = 2_000

_CODE = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class HealthResult:
    """What a plug-in's health() returns (H-2). unavailable_capabilities
    names declared capabilities the plug-in can't serve (§6.2 row 5)."""

    healthy: bool
    reason: str | None = None
    unavailable_capabilities: frozenset[str] = frozenset()


class HealthOutcome(StrEnum):
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    UNABLE_TO_REPORT = "unable_to_report"
    NOT_RUN = "not_run"


class HealthDetail(StrEnum):
    HEALTH_CHECK_RAISED = "health_check_raised"
    HEALTH_RESULT_INVALID = "health_result_invalid"
    HEALTH_CHECK_TIMEOUT = "health_check_timeout"


@dataclass(frozen=True)
class HealthCheck:
    """The classified outcome. reason is the plug-in's code when unhealthy;
    detail is set when unable to report; exception is the type's name only."""

    outcome: HealthOutcome
    reason: str | None = None
    detail: HealthDetail | None = None
    exception: str | None = None
    unavailable_capabilities: frozenset[str] = frozenset()

    @property
    def healthy(self) -> bool:
        return self.outcome is HealthOutcome.HEALTHY


NOT_RUN = HealthCheck(HealthOutcome.NOT_RUN)


def _is_code(value: object) -> bool:
    return isinstance(value, str) and _CODE.fullmatch(value) is not None


def _is_valid(result: object) -> bool:
    if not isinstance(result, HealthResult) or not isinstance(result.healthy, bool):
        return False
    unavailable = result.unavailable_capabilities
    if not isinstance(unavailable, frozenset) or not all(_is_code(n) for n in unavailable):
        return False
    return result.reason is None if result.healthy else _is_code(result.reason)


def _unable(detail: HealthDetail, exception: str | None = None) -> HealthCheck:
    return HealthCheck(HealthOutcome.UNABLE_TO_REPORT, detail=detail, exception=exception)


def run_health_check(plugin: object, bound_ms: float = HEALTH_CHECK_BOUND_MS) -> HealthCheck:
    if isinstance(bound_ms, bool) or not isinstance(bound_ms, int | float) or not bound_ms > 0:
        raise ValueError("bound_ms must be a positive number")
    outcome: list[tuple[bool, object]] = []

    def call() -> None:
        try:
            outcome.append((True, plugin.health()))  # type: ignore[attr-defined]
        except BaseException as exc:
            outcome.append((False, exc))

    thread = threading.Thread(target=call, name="hera-plugin-health", daemon=True)
    thread.start()
    thread.join(bound_ms / 1000)
    if thread.is_alive() or not outcome:
        return _unable(HealthDetail.HEALTH_CHECK_TIMEOUT)
    returned, value = outcome[0]
    if not returned:
        return _unable(HealthDetail.HEALTH_CHECK_RAISED, type(value).__name__)
    if not isinstance(value, HealthResult) or not _is_valid(value):
        return _unable(HealthDetail.HEALTH_RESULT_INVALID)
    if not value.healthy:
        return HealthCheck(HealthOutcome.UNHEALTHY, reason=value.reason)
    return HealthCheck(
        HealthOutcome.HEALTHY, unavailable_capabilities=value.unavailable_capabilities
    )
