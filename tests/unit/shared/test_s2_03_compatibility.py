# component: tier_split_test_suite
# role: s2_03_plugin_compatibility
# consumes: guardian/shared/plugins/compatibility.py, guardian/shared/plugins/health.py,
#           guardian/shared/plugins/checks.py, guardian/shared/plugins/registry.py
# produces: pytest_results
# db_role: none

"""S2-03: compatibility and start-up health checks (roadmap S2-03; S1-03a §4 to
§6, AC-1 to AC-5, AC-8, AC-10 to AC-12, AC-14 as CT-47 allocates them; CT-45,
CT-46). Plug-ins reached through the registry are fake distributions written
to a fresh tmp_path directory per discovery (S2-02 handover rule 30)."""

import dataclasses
import itertools
import sys
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest

from guardian.shared.plugins.checks import PluginCheck, check_plugin
from guardian.shared.plugins.compatibility import (
    CompatibilityReason,
    CompatibilityResult,
    PointSpec,
    check_compatibility,
)
from guardian.shared.plugins.declaration import PluginDeclaration, PluginPoint, Tier
from guardian.shared.plugins.health import (
    HEALTH_CHECK_BOUND_MS,
    HealthCheck,
    HealthDetail,
    HealthOutcome,
    HealthResult,
    run_health_check,
)
from guardian.shared.plugins.registry import RegistryReason, discover

REPO = Path(__file__).resolve().parents[3]
SECRET = "s2-03-planted-secret-7Q"
R = CompatibilityReason
ALL_TIERS = frozenset(Tier)
_ids = itertools.count()


@runtime_checkable
class MemoryLike(Protocol):
    def remember(self, text: str) -> str: ...

    def health(self) -> HealthResult: ...


def _spec(**changes) -> PointSpec:
    fields = {
        "point": PluginPoint.MEMORY_PROVIDER,
        "interface": MemoryLike,
        "current_api_version": 2,
        "supported_api_versions": frozenset({1, 2}),
        "mandatory_capabilities": frozenset({"recall"}),
        "optional_capabilities": frozenset({"summarise", "share"}),
        "optional_capability_tiers": {"share": frozenset({Tier.ENTERPRISE})},
    }
    return PointSpec(**{**fields, **changes})


def _declaration(**changes) -> PluginDeclaration:
    fields = {
        "point": PluginPoint.MEMORY_PROVIDER,
        "plugin_id": "fake",
        "api_version": 2,
        "tiers": ALL_TIERS,
        "capabilities": frozenset({"recall"}),
    }
    return PluginDeclaration(**{**fields, **changes})


def _clean(value) -> None:
    """AC-14: no planted secret in a result, any of its fields, or its text."""
    assert SECRET not in str(value) and SECRET not in repr(value)
    if dataclasses.is_dataclass(value):
        for item in dataclasses.fields(value):
            _clean(getattr(value, item.name))
    elif isinstance(value, tuple | frozenset):
        for item in value:
            _clean(item)


def _compat(spec=None, tier=Tier.PROFESSIONAL, **changes) -> CompatibilityResult:
    result = check_compatibility(spec or _spec(), tier, _declaration(**changes))
    _clean(result)
    return result


# Fake plug-ins reached through the registry. CALLS records every health() call.

DOUBLE = """\
import threading
from guardian.shared.plugins.declaration import PluginDeclaration, PluginPoint, Tier
from guardian.shared.plugins.health import HealthResult

CALLS = []
RELEASE = threading.Event()

class Plugin:
    hera_class = "security_critical"

    def remember(self, text):
        return text

    def health(self):
        CALLS.append(1)
        return {health}

def _raise():
    raise RuntimeError("token={secret}")

def _block():
    RELEASE.wait(10)
    return HealthResult(True)

class NotMemory:
    def health(self):
        CALLS.append(1)
        return HealthResult(True)

plugin = Plugin()
plugin.hera_plugin = PluginDeclaration(
    PluginPoint.MEMORY_PROVIDER, "fake", {api_version}, {tiers}, {capabilities}
)
not_memory = NotMemory()
not_memory.hera_plugin = plugin.hera_plugin
"""


def _install(root: Path, version: str = "1.2.3", attribute: str = "plugin", **source) -> str:
    fields = {
        "health": "HealthResult(True)",
        "api_version": "2",
        "tiers": "frozenset(Tier)",
        "capabilities": "frozenset({'recall', 'summarise'})",
        "secret": SECRET,
        **source,
    }
    module = f"s2_03_fake_plugin_{next(_ids)}"
    (root / f"{module}.py").write_text(DOUBLE.format(**fields), encoding="utf-8")
    _dist(root, "hera-fake", version, {"memory_provider.fake": f"{module}:{attribute}"})
    return module


def _dist(root: Path, name: str, version: str, entries: dict[str, str]) -> None:
    info = root / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8"
    )
    lines = ["[hera.plugins]"] + [f"{key} = {value}" for key, value in entries.items()]
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name, module in list(sys.modules.items()):
        if name.startswith("s2_03_fake_plugin_") and hasattr(module, "RELEASE"):
            module.RELEASE.set()


def _run(root: Path, tier=Tier.PROFESSIONAL, spec=None, bound_ms=1_000) -> PluginCheck:
    record = check_plugin(discover([str(root)]), spec or _spec(), tier, bound_ms)
    _clean(record)
    return record


def _calls(module: str) -> int:
    return len(sys.modules[module].CALLS) if module in sys.modules else 0


# AC-1, AC-2: the API version (A-4 to A-6, §4.3)


@pytest.mark.parametrize("version", [2, 1])
def test_current_or_another_supported_version_is_compatible(version):
    result = _compat(api_version=version)
    assert result.compatible and result.reasons == ()
    assert result.available_capabilities == {"recall"}


@pytest.mark.parametrize(
    ("version", "reason"),
    [
        (3, R.API_VERSION_UNSUPPORTED),
        (7, R.API_VERSION_UNSUPPORTED),
        (0, R.API_VERSION_MALFORMED),
        (-1, R.API_VERSION_MALFORMED),
        (None, R.API_VERSION_MISSING),
        (True, R.API_VERSION_MALFORMED),
        ("1", R.API_VERSION_MALFORMED),
        (1.0, R.API_VERSION_MALFORMED),
        (2.0, R.API_VERSION_MALFORMED),
    ],
)
def test_version_outside_the_set_missing_or_malformed_is_incompatible(version, reason):
    result = _compat(api_version=version)
    assert not result.compatible
    assert result.reasons == (reason,)
    assert result.available_capabilities == frozenset()


def test_every_failure_is_reported_in_a_fixed_order():
    result = _compat(api_version=None, tiers={"professional"}, capabilities=["recall"])
    assert result.reasons == (
        R.API_VERSION_MISSING,
        RegistryReason.DECLARATION_MALFORMED,
        R.CAPABILITIES_MALFORMED,
    )
    result = _compat(api_version=9, tiers=frozenset({Tier.COMMUNITY}), capabilities=frozenset())
    assert result.reasons == (
        R.API_VERSION_UNSUPPORTED,
        R.WRONG_TIER,
        R.CAPABILITY_REQUIRED_MISSING,
    )


# AC-3: the package version is never compared (A-3, A-7)


def test_package_version_does_not_change_the_outcome(tmp_path, monkeypatch):
    outcomes = []
    for version in ["1.0.0", "9.9.9"]:
        root = tmp_path / version
        root.mkdir()
        monkeypatch.syspath_prepend(str(root))
        _install(root, version=version, api_version="3")
        record = _run(root)
        assert record.entries[0].distribution_version == version
        outcomes.append((record.compatibility, record.health))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0].reasons == (R.API_VERSION_UNSUPPORTED,)
    assert outcomes[0][1].outcome is HealthOutcome.NOT_RUN


# AC-4: an incompatible or unresolved plug-in is never health-checked (H-4)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ({"api_version": "None"}, R.API_VERSION_MISSING),
        ({"api_version": "'2'"}, R.API_VERSION_MALFORMED),
        ({"api_version": "3"}, R.API_VERSION_UNSUPPORTED),
        ({"tiers": "{'professional'}"}, RegistryReason.DECLARATION_MALFORMED),
        ({"tiers": "frozenset({Tier.COMMUNITY})"}, R.WRONG_TIER),
        ({"capabilities": "['recall']"}, R.CAPABILITIES_MALFORMED),
        ({"capabilities": "frozenset()"}, R.CAPABILITY_REQUIRED_MISSING),
    ],
)
def test_incompatible_plugin_is_not_health_checked(site, source, reason):
    module = _install(site, **source)

    record = _run(site)

    assert record.registry_reason is None
    assert record.compatibility.reasons == (reason,)
    assert record.health.outcome is HealthOutcome.NOT_RUN
    assert record.available_capabilities == frozenset()
    assert _calls(module) == 0


@pytest.mark.parametrize(
    ("attribute", "reason"),
    [
        ("missing", RegistryReason.LOAD_FAILED),
        ("not_memory", RegistryReason.INTERFACE_MISMATCH),
        ("Plugin", RegistryReason.DECLARATION_MISSING),
    ],
)
def test_registry_failure_is_passed_through_and_nothing_else_runs(site, attribute, reason):
    module = _install(site, attribute=attribute)

    record = _run(site)

    assert record.registry_reason is reason
    assert record.entries[0].name == "memory_provider.fake"
    assert record.compatibility is None
    assert record.health.outcome is HealthOutcome.NOT_RUN
    assert _calls(module) == 0


def test_not_installed_and_ambiguous_are_passed_through(site):
    assert _run(site).registry_reason is RegistryReason.NOT_INSTALLED
    other = site / "two"
    other.mkdir()
    module = _install(other)
    _dist(other, "hera-other", "1.0", {"memory_provider.other": f"{module}:plugin"})

    record = _run(other)

    assert record.registry_reason is RegistryReason.AMBIGUOUS_PROVIDER
    assert [entry.name for entry in record.entries] == [
        "memory_provider.fake",
        "memory_provider.other",
    ]
    assert record.compatibility is None and _calls(module) == 0


# AC-5: health outcomes (H-2, H-6 to H-8)


def test_healthy_plugin_is_checked_once(site):
    module = _install(site)

    record = _run(site)

    assert record.compatibility.compatible
    assert record.health == HealthCheck(HealthOutcome.HEALTHY)
    assert record.health.healthy
    assert record.available_capabilities == {"recall", "summarise"}
    assert _calls(module) == 1


def test_unhealthy_plugin_keeps_its_reason_code(site):
    _install(site, health="HealthResult(False, 'store_unreachable')")

    record = _run(site)

    assert record.health == HealthCheck(HealthOutcome.UNHEALTHY, reason="store_unreachable")
    assert not record.health.healthy and record.available_capabilities == frozenset()


def test_raising_health_check_keeps_the_type_never_the_text(site):
    _install(site, health="_raise()")

    record = _run(site)

    assert record.health.outcome is HealthOutcome.UNABLE_TO_REPORT
    assert record.health.detail is HealthDetail.HEALTH_CHECK_RAISED
    assert record.health.exception == "RuntimeError"
    assert not record.health.healthy


@pytest.mark.parametrize(
    "health",
    [
        "None",
        "{'healthy': True}",
        "HealthResult('yes')",
        "HealthResult(1)",
        "HealthResult(True, 'unexpected_reason')",
        "HealthResult(False)",
        "HealthResult(False, 'Not A Code')",
        f"HealthResult(False, 'token={SECRET}')",
        "HealthResult(True, None, {'recall'})",
        f"HealthResult(True, None, frozenset({{'{SECRET}'}}))",
    ],
)
def test_invalid_health_result_is_unable_to_report(site, health):
    _install(site, health=health)

    record = _run(site)

    assert record.health == HealthCheck(
        HealthOutcome.UNABLE_TO_REPORT, detail=HealthDetail.HEALTH_RESULT_INVALID
    )


def test_blocked_health_check_times_out_promptly_and_is_abandoned(site):
    module = _install(site, health="_block()")

    started = time.monotonic()
    record = _run(site, bound_ms=50)
    elapsed = time.monotonic() - started

    assert record.health == HealthCheck(
        HealthOutcome.UNABLE_TO_REPORT, detail=HealthDetail.HEALTH_CHECK_TIMEOUT
    )
    assert elapsed < 2
    assert _calls(module) == 1


def test_bound_is_the_host_constant_and_must_be_positive():
    assert HEALTH_CHECK_BOUND_MS == 2_000

    class Fine:
        def health(self):
            return HealthResult(True)

    assert run_health_check(Fine()).healthy
    for bad in [0, -1, True, "50", None]:
        with pytest.raises(ValueError):
            run_health_check(Fine(), bad)


# AC-8: a declared class has no effect (A-2)


def test_a_declared_class_changes_nothing(site):
    @dataclasses.dataclass(frozen=True)
    class WithClass(PluginDeclaration):
        plugin_class: str = "optional"

    base = _declaration(tiers=frozenset({Tier.ENTERPRISE}))
    classed = WithClass(**dataclasses.asdict(base) | {"tiers": base.tiers})
    for tier in Tier:
        assert check_compatibility(_spec(), tier, classed) == check_compatibility(
            _spec(), tier, base
        )
    _install(site)  # Plugin.hera_class = "security_critical" on the object
    assert _run(site).health.healthy


# AC-10: tiers (C-4, C-5)


@pytest.mark.parametrize("tier", list(Tier))
def test_declared_tiers_excluding_the_effective_tier_is_wrong_tier(tier):
    result = _compat(tier=tier, tiers=ALL_TIERS - {tier})
    assert result.reasons == (R.WRONG_TIER,)
    assert _compat(tier=tier, tiers=frozenset()).reasons == (R.WRONG_TIER,)
    assert _compat(tier=tier, tiers=frozenset({tier})).compatible


def test_evolution_engine_below_enterprise_is_wrong_tier_whatever_it_declares():
    spec = _spec(
        point=PluginPoint.EVOLUTION_ENGINE,
        permitted_tiers=frozenset({Tier.ENTERPRISE}),
    )
    declaration = _declaration(point=PluginPoint.EVOLUTION_ENGINE)
    for tier in [Tier.COMMUNITY, Tier.PROFESSIONAL]:
        assert check_compatibility(spec, tier, declaration).reasons == (R.WRONG_TIER,)
    assert check_compatibility(spec, Tier.ENTERPRISE, declaration).compatible


@pytest.mark.parametrize(
    "tiers", [None, {"professional"}, frozenset({"professional"}), "professional"]
)
def test_malformed_tiers_is_declaration_malformed(tiers):
    result = _compat(tiers=tiers)
    assert RegistryReason.DECLARATION_MALFORMED in result.reasons
    assert not result.compatible


# AC-11, U-5 (CT-46): capabilities (C-1, §6.2)


def test_missing_mandatory_capability_is_incompatible_and_named():
    result = _compat(capabilities=frozenset({"summarise"}))
    assert result.reasons == (R.CAPABILITY_REQUIRED_MISSING,)
    assert result.missing_capabilities == {"recall"}
    assert result.available_capabilities == frozenset()


@pytest.mark.parametrize("capabilities", [None, ["recall"], {"recall"}, frozenset({1}), "recall"])
def test_malformed_capabilities_is_incompatible(capabilities):
    result = _compat(capabilities=capabilities)
    assert result.reasons == (R.CAPABILITIES_MALFORMED,)
    assert result.available_capabilities == frozenset()


def test_unknown_capability_is_ignored_and_reported():
    result = _compat(capabilities=frozenset({"recall", "telepathy", "Recall"}))
    assert result.compatible
    assert result.unknown_capabilities == {"telepathy", "Recall"}
    assert result.available_capabilities == {"recall"}


@pytest.mark.parametrize(
    ("tier", "available", "not_permitted"),
    [
        (Tier.PROFESSIONAL, {"recall", "summarise"}, {"share"}),
        (Tier.ENTERPRISE, {"recall", "summarise", "share"}, set()),
    ],
)
def test_optional_capability_not_permitted_at_the_tier_is_unavailable(
    tier, available, not_permitted
):
    result = _compat(tier=tier, capabilities=frozenset({"recall", "summarise", "share"}))
    assert result.compatible
    assert result.not_permitted_capabilities == not_permitted
    assert result.available_capabilities == available


def test_capability_reported_unavailable_by_health_is_not_available(site):
    _install(site, health="HealthResult(True, None, frozenset({'summarise', 'telepathy'}))")

    record = _run(site)

    assert record.health.healthy
    assert record.health.unavailable_capabilities == {"summarise", "telepathy"}
    assert record.compatibility.available_capabilities == {"recall", "summarise"}
    assert record.available_capabilities == {"recall"}


# AC-12: compatibility and health are separate records (H-9)


def test_compatible_unhealthy_and_incompatible_not_run_are_distinguishable(tmp_path, monkeypatch):
    unhealthy, incompatible = tmp_path / "a", tmp_path / "b"
    for root in (unhealthy, incompatible):
        root.mkdir()
        monkeypatch.syspath_prepend(str(root))
    _install(unhealthy, health="HealthResult(False, 'store_unreachable')")
    _install(incompatible, api_version="3")

    first, second = _run(unhealthy), _run(incompatible)

    assert first.compatibility.compatible and first.health.outcome is HealthOutcome.UNHEALTHY
    assert not second.compatibility.compatible
    assert second.health.outcome is HealthOutcome.NOT_RUN
    assert first != second


# Spec and tier validation: programming errors, not plug-in outcomes


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"point": "memory_provider"}, TypeError),
        ({"interface": object()}, TypeError),
        ({"current_api_version": 0}, ValueError),
        ({"current_api_version": True}, ValueError),
        ({"supported_api_versions": {1, 2}}, TypeError),
        ({"supported_api_versions": frozenset()}, ValueError),
        ({"supported_api_versions": frozenset({1, "2"})}, ValueError),
        ({"supported_api_versions": frozenset({1})}, ValueError),
        ({"mandatory_capabilities": {"recall"}}, TypeError),
        ({"mandatory_capabilities": frozenset({"Recall"})}, ValueError),
        ({"optional_capabilities": frozenset({"recall", "share"})}, ValueError),
        ({"permitted_tiers": frozenset()}, ValueError),
        ({"permitted_tiers": frozenset({"enterprise"})}, TypeError),
        ({"optional_capability_tiers": [("share", ALL_TIERS)]}, TypeError),
        ({"optional_capability_tiers": {"recall": ALL_TIERS}}, ValueError),
        ({"optional_capability_tiers": {"share": frozenset()}}, ValueError),
    ],
)
def test_invalid_spec_raises(changes, error):
    with pytest.raises(error):
        _spec(**changes)


def test_spec_defaults_and_frozen_limits():
    spec = _spec(optional_capability_tiers={})
    assert spec.permitted_tiers == ALL_TIERS
    with pytest.raises(TypeError):
        spec.optional_capability_tiers["share"] = ALL_TIERS


def test_non_tier_effective_tier_or_wrong_inputs_raise(tmp_path):
    with pytest.raises(TypeError):
        check_compatibility(_spec(), "professional", _declaration())
    with pytest.raises(TypeError):
        check_compatibility(_spec(), Tier.PROFESSIONAL, {"api_version": 2})
    with pytest.raises(ValueError):
        check_compatibility(_spec(), Tier.PROFESSIONAL, _declaration(point=PluginPoint.TENANCY))
    with pytest.raises(TypeError):
        check_plugin(discover([str(tmp_path)]), _spec(), "professional")


# Boundary: the new modules load no gateway or fleet module (S2-01)
