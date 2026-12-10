# component: shared_plugins
# role: plugin_fail_closed_start
# consumes: guardian/shared/plugins/checks.py, guardian/shared/plugins/classes.py,
#           guardian/shared/plugins/registry.py, guardian/shared/plugins/versions.py,
#           guardian/shared/points/step_gate.py
# produces: CORE_POINT_SPECS, DEFAULT_DISABLED, LICENCE_REQUIRED, StartOutcome,
#           PointOutcome, StartupReport, PluginStartRefused, decide_point,
#           run_startup_checks, no_effective_tier, make_startup_hook
# db_role: none

"""Fail-closed start (roadmap S2-03b; S1-03a §7, §8 rows 1 to 21, AC-6, AC-7's
start-up half, AC-9, AC-10, AC-13, AC-14; S1-05 V-6, EP-8, EP-10; CT-28 (5),
CT-30, CT-48 to CT-51).

decide_point() is pure: from a point's class and its S2-03 PluginCheck it
gives one outcome:
- refuse: a security-critical point whose plug-in is not installed, can't be
  loaded, is ambiguous (two or more installed names, CT-48) or duplicated
  (EP-8), is incompatible, unhealthy or unable to report (rows 1 to 8), or is
  configured off; or an unlicensed point with a plug-in installed (CT-28 (5),
  `licence_required`);
- core_default: an optional point whose plug-in is missing or fails anything
  (rows 13 to 16, 18), or a not_at_tier point (`wrong_tier` if installed);
- active: compatible and healthy (rows 9, 17);
- disabled: an optional point configured off whose plug-in is compatible.
  Its health check never runs (O-5, S1-03d EV-11); its module is still
  imported, because the declaration is read from the loaded object.
A security-critical point never yields core_default (AC-7, start-up half;
the run-time half is S2-11's and S2-12's, CT-51).

An outcome carries the point, the plugin_id(s), reason codes and the
providing distributions (EP-10). Never exception text or a plug-in's free
text (S-4, O-4, AC-14): a health reason is already a validated code, and an
unknown capability is counted, not named.

run_startup_checks() checks the points that have a spec, logs one status line
per point and raises PluginStartRefused, naming every refusing point, if any
refuses. A point without a spec isn't checked (its spec comes with S2-04 to
S2-10, into CORE_POINT_SPECS).

make_startup_hook() builds the start-up hook install_lifecycle registers
(H-5): V-6 first, then the point checks at the effective tier. Until S2-18
reads the licence, the tier provider gives None and the point checks are
skipped with one log line (CT-49). Raising stops the process before it
serves (S-2).
"""

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from guardian.shared.plugins.checks import PluginCheck, check_plugin
from guardian.shared.plugins.classes import PluginClass, plugin_class
from guardian.shared.plugins.compatibility import CompatibilityReason, PointSpec
from guardian.shared.plugins.declaration import PluginPoint, Tier
from guardian.shared.plugins.health import HEALTH_CHECK_BOUND_MS
from guardian.shared.plugins.registry import (
    DiscoveryProblem,
    PluginRegistry,
    RegistryReason,
    discover,
)
from guardian.shared.plugins.versions import check_package_versions
from guardian.shared.points.step_gate import STEP_GATE_SPEC

logger = logging.getLogger(__name__)

# Each point's spec is added by its owner (S2-04 to S2-10).
CORE_POINT_SPECS: tuple[PointSpec, ...] = (STEP_GATE_SPEC,)
# The evolution engine is off by default (CT-14; S1-03d EV-9). Where its enable
# setting lives is S2-10's.
DEFAULT_DISABLED = frozenset({PluginPoint.EVOLUTION_ENGINE})
LICENCE_REQUIRED = "licence_required"
DISABLED = "disabled"


class StartOutcome(StrEnum):
    REFUSE = "refuse"
    ACTIVE = "active"
    CORE_DEFAULT = "core_default"
    DISABLED = "disabled"


@dataclass(frozen=True)
class PointOutcome:
    """One point's start-up outcome and its status entry (O-4, EP-10)."""

    point: PluginPoint
    plugin_class: PluginClass
    outcome: StartOutcome
    reason: str | None = None
    detail: str | None = None
    plugin_ids: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    capabilities: frozenset[str] = frozenset()

    def describe(self) -> str:
        parts = [f"plug-in point {self.point.value}: {self.outcome.value}"]
        parts.append(f"class={self.plugin_class.value}")
        if self.plugin_ids:
            parts.append("plugin_id=" + ",".join(self.plugin_ids))
        if self.reason:
            parts.append(f"reason={self.reason}")
        if self.detail:
            parts.append(f"detail={self.detail}")
        if self.provenance:
            parts.append("from=" + "; ".join(self.provenance))
        return " ".join(parts)


@dataclass(frozen=True)
class StartupReport:
    tier: Tier
    outcomes: tuple[PointOutcome, ...]
    problems: tuple[DiscoveryProblem, ...] = ()

    @property
    def refused(self) -> tuple[PointOutcome, ...]:
        return tuple(o for o in self.outcomes if o.outcome is StartOutcome.REFUSE)


class PluginStartRefused(RuntimeError):
    """A security-critical point refused: the process must not start (S-1)."""

    def __init__(self, outcomes: Sequence[PointOutcome]) -> None:
        listed = "; ".join(outcome.describe() for outcome in outcomes)
        super().__init__(f"Refusing to start: {listed}")
        self.outcomes = tuple(outcomes)


def _compatibility_detail(check: PluginCheck) -> str | None:
    unknown = check.compatibility.unknown_capabilities if check.compatibility else ()
    return f"{CompatibilityReason.CAPABILITY_UNKNOWN.value}={len(unknown)}" if unknown else None


def decide_point(
    point_class: PluginClass, check: PluginCheck, *, disabled: bool = False
) -> PointOutcome:
    def out(outcome, reason=None, detail=None, capabilities=frozenset()) -> PointOutcome:
        return PointOutcome(
            check.point,
            point_class,
            outcome,
            reason,
            detail,
            tuple(entry.plugin_id for entry in check.entries),
            tuple(
                f"{entry.distribution or '?'} {entry.distribution_version or '?'}"
                for entry in check.entries
            ),
            capabilities,
        )

    if point_class in (PluginClass.UNLICENSED, PluginClass.NOT_AT_TIER):
        if not check.entries:
            return out(StartOutcome.CORE_DEFAULT, RegistryReason.NOT_INSTALLED.value)
        if point_class is PluginClass.UNLICENSED:
            return out(StartOutcome.REFUSE, LICENCE_REQUIRED)
        return out(StartOutcome.CORE_DEFAULT, CompatibilityReason.WRONG_TIER.value)

    critical = point_class is PluginClass.SECURITY_CRITICAL
    failed = StartOutcome.REFUSE if critical else StartOutcome.CORE_DEFAULT
    if check.registry_reason is not None:
        return out(failed, check.registry_reason.value)
    compatibility = check.compatibility
    if compatibility is None:
        raise ValueError("a check with no registry outcome needs a compatibility result")
    if not compatibility.compatible:
        others = ",".join(reason.value for reason in compatibility.reasons[1:])
        return out(failed, compatibility.reasons[0].value, others or None)
    if disabled:
        return out(StartOutcome.REFUSE, DISABLED) if critical else out(StartOutcome.DISABLED)
    health = check.health
    if not health.healthy:
        detail = health.reason or (health.detail.value if health.detail else None)
        return out(failed, health.outcome.value, detail)
    return out(
        StartOutcome.ACTIVE,
        detail=_compatibility_detail(check),
        capabilities=check.available_capabilities,
    )


def _log(outcome: PointOutcome) -> None:
    if outcome.outcome is StartOutcome.REFUSE:
        level = logging.ERROR
    elif outcome.outcome is StartOutcome.CORE_DEFAULT and outcome.plugin_ids:
        level = logging.WARNING
    else:
        level = logging.INFO
    logger.log(level, "%s", outcome.describe())


def run_startup_checks(
    registry: PluginRegistry,
    specs: Iterable[PointSpec],
    tier: Tier,
    *,
    disabled: frozenset[PluginPoint] = frozenset(),
    bound_ms: float = HEALTH_CHECK_BOUND_MS,
) -> StartupReport:
    if not isinstance(tier, Tier):
        raise TypeError("tier must be a Tier")
    by_point: dict[PluginPoint, PointSpec] = {}
    for spec in specs:
        if not isinstance(spec, PointSpec):
            raise TypeError("specs must be PointSpec instances")
        if spec.point in by_point:
            raise ValueError(f"two specs for {spec.point.value}")
        by_point[spec.point] = spec

    outcomes = []
    for point in PluginPoint:
        spec = by_point.get(point)
        if spec is None:
            continue
        point_class = plugin_class(point, tier)
        off = point in disabled
        if point_class in (PluginClass.UNLICENSED, PluginClass.NOT_AT_TIER):
            check = PluginCheck(point, registry.entries(point))
        else:
            check = check_plugin(registry, spec, tier, bound_ms, run_health=not off)
        outcome = decide_point(point_class, check, disabled=off)
        _log(outcome)
        outcomes.append(outcome)
    for problem in registry.problems:
        logger.warning(
            "plug-in entry point %r from %s not used: %s",
            problem.name,
            problem.distribution or "?",
            problem.reason,
        )

    report = StartupReport(tier, tuple(outcomes), registry.problems)
    if report.refused:
        raise PluginStartRefused(report.refused)
    return report


def no_effective_tier() -> Tier | None:
    """The tier provider until S2-18 reads the licence (CT-49)."""
    return None


def make_startup_hook(
    *,
    tier_provider: Callable[[], Tier | None] = no_effective_tier,
    specs: Iterable[PointSpec] = CORE_POINT_SPECS,
    path: Sequence[str] | None = None,
    disabled: frozenset[PluginPoint] = DEFAULT_DISABLED,
    bound_ms: float = HEALTH_CHECK_BOUND_MS,
) -> Callable[[], StartupReport | None]:
    """The start-up hook: V-6, then one discovery and the point checks."""

    def check_plugins_at_startup() -> StartupReport | None:
        check_package_versions(path)
        tier = tier_provider()
        if tier is None:
            logger.info(
                "plug-in point checks didn't run: no effective tier is established "
                "yet (the licence is read at start-up from S2-18)"
            )
            return None
        return run_startup_checks(discover(path), specs, tier, disabled=disabled, bound_ms=bound_ms)

    return check_plugins_at_startup
