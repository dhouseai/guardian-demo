# component: shared_plugins
# role: plugin_startup_checks
# consumes: guardian/shared/plugins/compatibility.py, guardian/shared/plugins/health.py,
#           guardian/shared/plugins/registry.py
# produces: PluginCheck, check_plugin
# db_role: none

"""One point's start-up checks, in S1-03a's order (roadmap S2-03; S1-03a
states 1 to 4, H-4, H-9).

check_plugin() looks the point's plug-in up in the registry. A
PluginLookupError is recorded unchanged (its reason, entries and detail) and
nothing else runs. Otherwise compatibility is checked, and the health check
runs only if the plug-in is compatible (H-4).

The record keeps the registry outcome, the compatibility result and the
health check as separate fields (H-9, AC-12). It decides nothing about
starting, falling back or reporting: that is S2-03b's (startup.py).
run_health=False checks compatibility without a health check, for a point
disabled by configuration (S1-03a O-5, S1-03d EV-11); check_compatibility()
and run_health_check() also stay callable on their own.
"""

from dataclasses import dataclass

from guardian.shared.plugins.compatibility import (
    CompatibilityResult,
    PointSpec,
    check_compatibility,
)
from guardian.shared.plugins.declaration import DECLARATION_ATTRIBUTE, PluginPoint, Tier
from guardian.shared.plugins.health import (
    HEALTH_CHECK_BOUND_MS,
    NOT_RUN,
    HealthCheck,
    run_health_check,
)
from guardian.shared.plugins.registry import (
    PluginEntry,
    PluginLookupError,
    PluginRegistry,
    RegistryReason,
)


@dataclass(frozen=True)
class PluginCheck:
    """A point's start-up record. entries is the registry's provenance (the
    resolved entry, or those the lookup error named); diagnosis only (A-3)."""

    point: PluginPoint
    entries: tuple[PluginEntry, ...] = ()
    registry_reason: RegistryReason | None = None
    registry_detail: str = ""
    compatibility: CompatibilityResult | None = None
    health: HealthCheck = NOT_RUN

    @property
    def available_capabilities(self) -> frozenset[str]:
        """Compatible and healthy only, minus what health reported unavailable
        (§6.2 row 5, capability_unavailable)."""
        if self.compatibility is None or not self.health.healthy:
            return frozenset()
        return self.compatibility.available_capabilities - self.health.unavailable_capabilities


def check_plugin(
    registry: PluginRegistry,
    spec: PointSpec,
    effective_tier: Tier,
    bound_ms: float = HEALTH_CHECK_BOUND_MS,
    *,
    run_health: bool = True,
) -> PluginCheck:
    if not isinstance(effective_tier, Tier):
        raise TypeError("effective_tier must be a Tier")
    try:
        plugin = registry.lookup(spec.point, spec.interface)
    except PluginLookupError as exc:
        return PluginCheck(spec.point, exc.entries, exc.reason, exc.detail)
    entries = registry.entries(spec.point)
    declaration = getattr(plugin, DECLARATION_ATTRIBUTE)
    compatibility = check_compatibility(spec, effective_tier, declaration)
    if not compatibility.compatible or not run_health:
        return PluginCheck(spec.point, entries, compatibility=compatibility)
    health = run_health_check(plugin, bound_ms)
    return PluginCheck(spec.point, entries, compatibility=compatibility, health=health)
