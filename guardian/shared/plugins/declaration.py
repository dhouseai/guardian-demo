# component: shared_plugins
# role: plugin_declaration
# consumes: none
# produces: ENTRY_POINT_GROUP, DECLARATION_ATTRIBUTE, PluginPoint, Tier,
#           PluginDeclaration, parse_entry_point_name, is_well_formed_api_version
# db_role: none

"""What a plug-in declares, fixed once in core (S1-05 EP-1 to EP-3, Q-9;
S1-03a A-1, A-6, U-3; CT-44).

A plug-in is one entry point in the `hera.plugins` group, named
`<point>.<plugin_id>`. `<point>` is one of the eight PluginPoint values;
`<plugin_id>` starts with a lowercase letter and continues with lowercase
letters, digits and underscores. The entry point resolves to the plug-in
object, which carries its PluginDeclaration in the `hera_plugin` attribute.

The name is a locator, not the authority (EP-4): the registry refuses a
plug-in whose declaration names a different point or plugin_id.

A plug-in API version is a positive integer, and each point versions
separately (U-3). Whether a declared version is in the host's supported set
is S2-03's check; this module only fixes the form, so a value of another
form is `api_version_malformed` there (A-6). The declaration carries no class:
the host assigns it (A-2).
"""

import re
from dataclasses import dataclass
from enum import StrEnum

ENTRY_POINT_GROUP = "hera.plugins"
DECLARATION_ATTRIBUTE = "hera_plugin"

_PLUGIN_ID = re.compile(r"[a-z][a-z0-9_]*")


class PluginPoint(StrEnum):
    """The eight plug-in points Stage 2 builds (S1-02 I-6, S1-05 EP-3)."""

    STEP_GATE = "step_gate"
    DATA_PROXY = "data_proxy"
    RUNNER_POOL = "runner_pool"
    MEMORY_PROVIDER = "memory_provider"
    TENANCY = "tenancy"
    TRACE_EXPORTER = "trace_exporter"
    COMPLIANCE_PACK = "compliance_pack"
    EVOLUTION_ENGINE = "evolution_engine"


class Tier(StrEnum):
    """The tiers a plug-in can declare itself for (S1-03a A-1, C-4)."""

    COMMUNITY = "community"
    PROFESSIONAL = "professional"
    ENTERPRISE = "enterprise"


@dataclass(frozen=True)
class PluginDeclaration:
    """A plug-in's S1-03a A-1 declaration.

    It isn't validated on construction: S2-03 reports a malformed
    api_version, tiers or capabilities with its own reason codes.
    """

    point: PluginPoint
    plugin_id: str
    api_version: int
    tiers: frozenset[Tier]
    capabilities: frozenset[str]


class EntryPointNameError(ValueError):
    """An entry-point name outside the `<point>.<plugin_id>` grammar."""

    def __init__(self, name: str, reason: str) -> None:
        super().__init__(f"entry point {name!r}: {reason}")
        self.name = name
        self.reason = reason


def parse_entry_point_name(name: str) -> tuple[PluginPoint, str]:
    """Split `<point>.<plugin_id>`; raise EntryPointNameError otherwise.

    The reason is `unknown_point` for a well-formed name whose point isn't one
    of the eight (S1-03a §7.1), and `entry_point_name_invalid` otherwise.
    """
    point, dot, plugin_id = name.partition(".")
    if not dot or not _PLUGIN_ID.fullmatch(point) or not _PLUGIN_ID.fullmatch(plugin_id):
        raise EntryPointNameError(name, "entry_point_name_invalid")
    try:
        return PluginPoint(point), plugin_id
    except ValueError:
        raise EntryPointNameError(name, "unknown_point") from None


def is_well_formed_api_version(value: object) -> bool:
    """True for a positive int (U-3). A bool is not a version."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1
