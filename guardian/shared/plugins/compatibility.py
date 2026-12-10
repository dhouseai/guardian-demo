# component: shared_plugins
# role: plugin_compatibility
# consumes: guardian/shared/plugins/declaration.py, guardian/shared/plugins/registry.py
# produces: PointSpec, CompatibilityReason, CompatibilityResult, check_compatibility
# db_role: none

"""API-version, tier and declared-capability compatibility (roadmap S2-03;
S1-03a §4, §6; CT-44, CT-46).

A PointSpec is what the host knows about one point: its current API version
and supported set (A-4), its mandatory and optional capability names (C-1)
and the tiers at which it and each optional capability may be used (C-5,
§6.3). Each point's owner builds its spec (S2-04 to S2-10); an invalid spec
is a programming error and raises on construction.

check_compatibility() is pure: no plug-in code runs. It reads only the five
A-1 fields of the declaration, so a declared class has no effect (A-2), and
never compares the distribution's name or version (A-3). Every failure is
reported, in a fixed order:
- api_version_missing / api_version_malformed / api_version_unsupported
  (exact membership of the supported set, A-5);
- declaration_malformed: tiers isn't a frozenset of Tier (§4.3);
- wrong_tier: the effective tier isn't declared (C-4) or isn't permitted for
  the point whatever the plug-in declares (C-5);
- capabilities_malformed: capabilities isn't a frozenset of str;
- capability_required_missing: a mandatory capability isn't declared.

Two outcomes don't make the plug-in incompatible: a declared name the host
doesn't know for the point is never used and is reported as
capability_unknown (U-5, CT-46), and a known optional capability not
permitted at the effective tier is reported as
capability_not_permitted_at_tier and isn't available (§6.2).

Only known, permitted, declared capabilities are ever available, and none is
available unless the plug-in is compatible. Whether a compatible plug-in is
healthy is health.py's; what the host does with either is S2-03b's.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from guardian.shared.plugins.declaration import (
    PluginDeclaration,
    PluginPoint,
    Tier,
    is_well_formed_api_version,
)
from guardian.shared.plugins.registry import RegistryReason

_CAPABILITY = re.compile(r"[a-z][a-z0-9_]*")


class CompatibilityReason(StrEnum):
    API_VERSION_MISSING = "api_version_missing"
    API_VERSION_MALFORMED = "api_version_malformed"
    API_VERSION_UNSUPPORTED = "api_version_unsupported"
    WRONG_TIER = "wrong_tier"
    CAPABILITIES_MALFORMED = "capabilities_malformed"
    CAPABILITY_REQUIRED_MISSING = "capability_required_missing"
    CAPABILITY_UNKNOWN = "capability_unknown"
    CAPABILITY_NOT_PERMITTED_AT_TIER = "capability_not_permitted_at_tier"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"


def _is_set_of(value: object, kind: type) -> bool:
    return isinstance(value, frozenset) and all(isinstance(item, kind) for item in value)


def _names(value: object, what: str) -> None:
    if not _is_set_of(value, str):
        raise TypeError(f"{what} must be a frozenset of str")
    for name in value:
        if not _CAPABILITY.fullmatch(name):
            raise ValueError(f"{what}: {name!r} isn't a capability name")


def _tiers(value: object, what: str) -> None:
    if not _is_set_of(value, Tier):
        raise TypeError(f"{what} must be a frozenset of Tier")
    if not value:
        raise ValueError(f"{what} must not be empty")


@dataclass(frozen=True)
class PointSpec:
    """The host's view of one point (A-4, A-9, C-1, C-5, §6.3)."""

    point: PluginPoint
    interface: type
    current_api_version: int
    supported_api_versions: frozenset[int]
    mandatory_capabilities: frozenset[str]
    optional_capabilities: frozenset[str]
    permitted_tiers: frozenset[Tier] = frozenset(Tier)
    optional_capability_tiers: Mapping[str, frozenset[Tier]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.point, PluginPoint):
            raise TypeError("point must be a PluginPoint")
        if not isinstance(self.interface, type):
            raise TypeError("interface must be a type")
        if not is_well_formed_api_version(self.current_api_version):
            raise ValueError("current_api_version must be a positive int")
        supported = self.supported_api_versions
        if not isinstance(supported, frozenset):
            raise TypeError("supported_api_versions must be a frozenset")
        if not supported or not all(is_well_formed_api_version(v) for v in supported):
            raise ValueError("supported_api_versions must be non-empty positive ints")
        if self.current_api_version not in supported:
            raise ValueError("supported_api_versions must contain current_api_version")
        _names(self.mandatory_capabilities, "mandatory_capabilities")
        _names(self.optional_capabilities, "optional_capabilities")
        if self.mandatory_capabilities & self.optional_capabilities:
            raise ValueError("mandatory and optional capabilities must be disjoint")
        _tiers(self.permitted_tiers, "permitted_tiers")
        limits = self.optional_capability_tiers
        if not isinstance(limits, Mapping):
            raise TypeError("optional_capability_tiers must be a mapping")
        for name, tiers in limits.items():
            if name not in self.optional_capabilities:
                raise ValueError(f"optional_capability_tiers: {name!r} isn't optional")
            _tiers(tiers, f"optional_capability_tiers[{name!r}]")
        object.__setattr__(self, "optional_capability_tiers", MappingProxyType(dict(limits)))


@dataclass(frozen=True)
class CompatibilityResult:
    """One plug-in's compatibility outcome (§4.3, §6.2); recorded separately
    from its health (H-9)."""

    point: PluginPoint
    plugin_id: str
    effective_tier: Tier
    reasons: tuple[CompatibilityReason | RegistryReason, ...]
    missing_capabilities: frozenset[str] = frozenset()
    unknown_capabilities: frozenset[str] = frozenset()
    not_permitted_capabilities: frozenset[str] = frozenset()
    available_capabilities: frozenset[str] = frozenset()

    @property
    def compatible(self) -> bool:
        return not self.reasons


def check_compatibility(
    spec: PointSpec, effective_tier: Tier, declaration: PluginDeclaration
) -> CompatibilityResult:
    if not isinstance(spec, PointSpec):
        raise TypeError("spec must be a PointSpec")
    if not isinstance(effective_tier, Tier):
        raise TypeError("effective_tier must be a Tier")
    if not isinstance(declaration, PluginDeclaration):
        raise TypeError("declaration must be a PluginDeclaration")
    if declaration.point != spec.point:
        raise ValueError(f"declaration is for {declaration.point}, spec for {spec.point}")

    reasons: list[CompatibilityReason | RegistryReason] = []
    version = declaration.api_version
    if version is None:
        reasons.append(CompatibilityReason.API_VERSION_MISSING)
    elif not is_well_formed_api_version(version):
        reasons.append(CompatibilityReason.API_VERSION_MALFORMED)
    elif version not in spec.supported_api_versions:
        reasons.append(CompatibilityReason.API_VERSION_UNSUPPORTED)

    tiers = declaration.tiers
    tiers_ok = _is_set_of(tiers, Tier)
    if not tiers_ok:
        reasons.append(RegistryReason.DECLARATION_MALFORMED)
    if effective_tier not in spec.permitted_tiers or (tiers_ok and effective_tier not in tiers):
        reasons.append(CompatibilityReason.WRONG_TIER)

    declared = declaration.capabilities
    if not _is_set_of(declared, str):
        reasons.append(CompatibilityReason.CAPABILITIES_MALFORMED)
        return CompatibilityResult(
            spec.point, declaration.plugin_id, effective_tier, tuple(reasons)
        )

    missing = spec.mandatory_capabilities - declared
    if missing:
        reasons.append(CompatibilityReason.CAPABILITY_REQUIRED_MISSING)
    known = declared & (spec.mandatory_capabilities | spec.optional_capabilities)
    not_permitted = frozenset(
        name
        for name in known
        if name in spec.optional_capability_tiers
        and effective_tier not in spec.optional_capability_tiers[name]
    )
    return CompatibilityResult(
        spec.point,
        declaration.plugin_id,
        effective_tier,
        tuple(reasons),
        missing_capabilities=missing,
        unknown_capabilities=declared - known,
        not_permitted_capabilities=not_permitted,
        available_capabilities=frozenset() if reasons else known - not_permitted,
    )
