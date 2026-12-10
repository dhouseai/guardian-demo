# component: shared_plugins
# role: plugin_class_table
# consumes: guardian/shared/plugins/declaration.py
# produces: PluginClass, plugin_class
# db_role: none

"""The class of each point at each effective tier (roadmap S2-03b; S1-03a
§7.1, A-2; CT-14, CT-28 (5), CT-30).

The host assigns the class; a plug-in can't change it (A-2). Four classes:
- security_critical: the plug-in must be installed, compatible and healthy,
  or the host refuses to start (S-1 to S-4);
- optional: a failing or missing plug-in leaves the core default, with a
  status entry (O-1 to O-6);
- unlicensed: the core default applies, and an installed plug-in refuses to
  start, because it is a paid security-critical plug-in with no licence
  (CT-28 (5)). The step gate and data proxy at Community: their plug-ins are
  never permitted there (C-5, CT-1), so any installed one is paid;
- not_at_tier: the core default applies, and an installed plug-in is
  wrong_tier and isn't used, whatever it declares. Tenancy at Community
  (CT-30 U2-4) and the evolution engine below Enterprise (CT-14; S1-03d
  EV-12).

An optional point's paid plug-in at Community needs no class of its own: it
doesn't declare Community, so C-4 makes it wrong_tier (CT-28 (5)).
"""

from enum import StrEnum

from guardian.shared.plugins.declaration import PluginPoint, Tier


class PluginClass(StrEnum):
    SECURITY_CRITICAL = "security_critical"
    OPTIONAL = "optional"
    UNLICENSED = "unlicensed"
    NOT_AT_TIER = "not_at_tier"


_SC = PluginClass.SECURITY_CRITICAL
_OPT = PluginClass.OPTIONAL

# Community, Professional, Enterprise.
_TABLE: dict[PluginPoint, tuple[PluginClass, PluginClass, PluginClass]] = {
    PluginPoint.STEP_GATE: (PluginClass.UNLICENSED, _SC, _SC),
    PluginPoint.DATA_PROXY: (PluginClass.UNLICENSED, _SC, _SC),
    PluginPoint.TENANCY: (PluginClass.NOT_AT_TIER, _OPT, _SC),
    PluginPoint.RUNNER_POOL: (_OPT, _OPT, _OPT),
    PluginPoint.TRACE_EXPORTER: (_OPT, _OPT, _OPT),
    PluginPoint.MEMORY_PROVIDER: (_OPT, _OPT, _OPT),
    PluginPoint.COMPLIANCE_PACK: (_OPT, _OPT, _OPT),
    PluginPoint.EVOLUTION_ENGINE: (PluginClass.NOT_AT_TIER, PluginClass.NOT_AT_TIER, _OPT),
}

_COLUMN = {Tier.COMMUNITY: 0, Tier.PROFESSIONAL: 1, Tier.ENTERPRISE: 2}


def plugin_class(point: PluginPoint, effective_tier: Tier) -> PluginClass:
    if not isinstance(point, PluginPoint):
        raise TypeError("point must be a PluginPoint")
    if not isinstance(effective_tier, Tier):
        raise TypeError("effective_tier must be a Tier")
    return _TABLE[point][_COLUMN[effective_tier]]
