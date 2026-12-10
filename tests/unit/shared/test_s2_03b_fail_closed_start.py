# component: tier_split_test_suite
# role: s2_03b_fail_closed_start
# consumes: guardian/shared/plugins/startup.py, guardian/shared/plugins/classes.py,
#           guardian/shared/plugins/versions.py, guardian/shared/plugins/checks.py,
#           guardian/query_api/sse_response.py
# produces: pytest_results
# db_role: none

"""S2-03b: fail-closed start (roadmap S2-03b; S1-03a §7, §8, AC-6, AC-7's
start-up half, AC-9, AC-10's "never active", AC-13, AC-14; S1-05 AC-10 (V-6)
and AC-11 (EP-8); CT-28 (5), CT-30, CT-48 to CT-51). Plug-ins are fake
distributions written to a fresh tmp_path directory per discovery (S2-02
handover rule 30); the effective tier is injected (CT-49)."""

import itertools
import logging
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from guardian.query_api import sse_response
from guardian.shared.acs_client.guard import check_acs_configuration
from guardian.shared.anonymous_sweep import start_anonymous_sweeper
from guardian.shared.plugins.checks import PluginCheck
from guardian.shared.plugins.classes import PluginClass, plugin_class
from guardian.shared.plugins.compatibility import (
    CompatibilityReason,
    CompatibilityResult,
    PointSpec,
)
from guardian.shared.plugins.declaration import PluginPoint, Tier
from guardian.shared.plugins.health import HealthCheck, HealthDetail, HealthOutcome, HealthResult
from guardian.shared.plugins.registry import PluginEntry, RegistryReason, discover
from guardian.shared.plugins.startup import (
    DEFAULT_DISABLED,
    LICENCE_REQUIRED,
    PluginStartRefused,
    StartOutcome,
    decide_point,
    make_startup_hook,
    run_startup_checks,
)
from guardian.shared.plugins.versions import PackageVersionMismatch, check_package_versions

REPO = Path(__file__).resolve().parents[3]
SECRET = "s2-03b-planted-secret-9K"
P = PluginPoint
SC_POINTS = (P.STEP_GATE, P.DATA_PROXY)
PAID_TIERS = (Tier.PROFESSIONAL, Tier.ENTERPRISE)
OPTIONAL = [(p, t) for t in Tier for p in P if plugin_class(p, t) is PluginClass.OPTIONAL]
_ids = itertools.count()


@runtime_checkable
class Pluggable(Protocol):
    def health(self) -> HealthResult: ...


def _spec(point: PluginPoint) -> PointSpec:
    return PointSpec(point, Pluggable, 1, frozenset({1}), frozenset({"core"}), frozenset())


DOUBLE = """\
from guardian.shared.plugins.declaration import PluginDeclaration, PluginPoint, Tier
from guardian.shared.plugins.health import HealthResult

CALLS = []

class Plugin:
    def health(self):
        CALLS.append(1)
        {health}

class NotPlugin:
    pass

plugin = Plugin()
plugin.hera_plugin = PluginDeclaration(
    PluginPoint("{point}"), "{plugin_id}", {api_version}, {tiers}, {capabilities}
)
no_declaration = Plugin()
bad_declaration = Plugin()
bad_declaration.hera_plugin = "not a declaration"
not_plugin = NotPlugin()
not_plugin.hera_plugin = plugin.hera_plugin
"""

HEALTHY = "return HealthResult(True)"
UNHEALTHY = "return HealthResult(False, 'backend_down')"
RAISES = f"raise RuntimeError('token={SECRET}')"
INVALID = f"return HealthResult(False, 'token={SECRET}')"


def _dist(root: Path, name: str, version: str, entries: dict[str, str]) -> None:
    info = root / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8"
    )
    lines = ["[hera.plugins]"] + [f"{key} = {value}" for key, value in entries.items()]
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _install(root: Path, point: PluginPoint, plugin_id="fake", attribute="plugin", **source) -> str:
    """One fake plug-in in its own distribution; returns its module name."""
    fields = {
        "health": HEALTHY,
        "point": point.value,
        "plugin_id": plugin_id,
        "api_version": "1",
        "tiers": "frozenset(Tier)",
        "capabilities": "frozenset({'core'})",
        **source,
    }
    n = next(_ids)
    module = f"s2_03b_fake_plugin_{n}"
    (root / f"{module}.py").write_text(DOUBLE.format(**fields), encoding="utf-8")
    entry = f"{point.value}.{plugin_id}"
    _dist(root, f"hera-fake-{n}", "1.0.0", {entry: f"{module}:{attribute}"})
    return module


def _install_broken(root: Path, point: PluginPoint) -> str:
    n = next(_ids)
    module = f"s2_03b_broken_plugin_{n}"
    (root / f"{module}.py").write_text(f"raise RuntimeError('key={SECRET}')\n", encoding="utf-8")
    _dist(root, f"hera-broken-{n}", "1.0.0", {f"{point.value}.broken": f"{module}:plugin"})
    return module


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def _calls(*modules: str) -> int:
    return sum(len(sys.modules[m].CALLS) for m in modules if m in sys.modules)


def _run(root: Path, point: PluginPoint, tier: Tier, **kwargs):
    return run_startup_checks(discover([str(root)]), [_spec(point)], tier, bound_ms=1_000, **kwargs)


def _only(root: Path, point: PluginPoint, tier: Tier, **kwargs):
    (outcome,) = _run(root, point, tier, **kwargs).outcomes
    return outcome


def _messages(caplog) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


# AC-6: decision-table rows 1 to 8 refuse, for both security-critical points,
# at Professional and Enterprise (S-1, S-3; CT-48).


def _row(root: Path, point: PluginPoint, row: int) -> tuple[str, list[str], int]:
    """Set up one row; returns its reason code, the modules and health calls."""
    if row == 1:
        return RegistryReason.NOT_INSTALLED, [], 0
    if row == 2:
        return RegistryReason.LOAD_FAILED, [_install_broken(root, point)], 0
    if row == 3:
        return (
            CompatibilityReason.API_VERSION_UNSUPPORTED,
            [_install(root, point, api_version="9")],
            0,
        )
    if row == 4:
        return (
            RegistryReason.DECLARATION_MISSING,
            [_install(root, point, attribute="no_declaration")],
            0,
        )
    if row == 5:
        tiers = "frozenset({Tier.COMMUNITY})"
        return CompatibilityReason.WRONG_TIER, [_install(root, point, tiers=tiers)], 0
    if row == 6:
        modules = [_install(root, point, "one"), _install(root, point, "two")]
        return RegistryReason.AMBIGUOUS_PROVIDER, modules, 0
    if row == 7:
        return HealthOutcome.UNHEALTHY, [_install(root, point, health=UNHEALTHY)], 1
    return HealthOutcome.UNABLE_TO_REPORT, [_install(root, point, health=RAISES)], 1


@pytest.mark.parametrize("tier", PAID_TIERS)
@pytest.mark.parametrize("point", SC_POINTS)
@pytest.mark.parametrize("row", range(1, 9))
def test_security_critical_rows_1_to_8_refuse_to_start(site, row, point, tier, caplog):
    reason, modules, health_calls = _row(site, point, row)
    with pytest.raises(PluginStartRefused) as refused:
        _run(site, point, tier)
    (outcome,) = refused.value.outcomes
    assert outcome.point is point and outcome.outcome is StartOutcome.REFUSE
    assert outcome.reason == reason.value
    assert f"plug-in point {point.value}: refuse" in str(refused.value)
    assert f"reason={reason.value}" in str(refused.value)
    assert _calls(*modules) == health_calls
    assert SECRET not in str(refused.value) and SECRET not in _messages(caplog)


@pytest.mark.parametrize(
    ("attribute", "source", "reason"),
    [
        ("bad_declaration", {}, RegistryReason.DECLARATION_MALFORMED),
        ("not_plugin", {}, RegistryReason.INTERFACE_MISMATCH),
        (
            "plugin",
            {"capabilities": "frozenset()"},
            CompatibilityReason.CAPABILITY_REQUIRED_MISSING,
        ),
        ("plugin", {"capabilities": "None"}, CompatibilityReason.CAPABILITIES_MALFORMED),
        ("plugin", {"api_version": "None"}, CompatibilityReason.API_VERSION_MISSING),
        ("plugin", {"api_version": "'1'"}, CompatibilityReason.API_VERSION_MALFORMED),
    ],
)
def test_other_row_3_and_4_failures_refuse_with_no_health_call(site, attribute, source, reason):
    module = _install(site, P.STEP_GATE, attribute=attribute, **source)
    with pytest.raises(PluginStartRefused) as refused:
        _run(site, P.STEP_GATE, Tier.PROFESSIONAL)
    assert refused.value.outcomes[0].reason == reason.value
    assert _calls(module) == 0


def test_the_refusal_names_every_refusing_point(site):
    specs = [_spec(P.STEP_GATE), _spec(P.DATA_PROXY), _spec(P.MEMORY_PROVIDER)]
    with pytest.raises(PluginStartRefused) as refused:
        run_startup_checks(discover([str(site)]), specs, Tier.ENTERPRISE)
    assert [o.point for o in refused.value.outcomes] == [P.STEP_GATE, P.DATA_PROXY]
    assert "step_gate" in str(refused.value) and "data_proxy" in str(refused.value)


# AC-7 (start-up half, CT-51): a security-critical point never gets the core default.

_ENTRY = PluginEntry("step_gate.fake", P.STEP_GATE, "fake", "m:plugin", "hera-fake", "1.0.0")


def _compatibility(point, reasons=()) -> CompatibilityResult:
    return CompatibilityResult(point, "fake", Tier.PROFESSIONAL, tuple(reasons))


def _failing_checks(point: PluginPoint):
    for reason in RegistryReason:
        yield PluginCheck(point, (_ENTRY,), registry_reason=reason), False
    for reason in CompatibilityReason:
        yield PluginCheck(point, (_ENTRY,), compatibility=_compatibility(point, [reason])), False
    for health in (
        HealthCheck(HealthOutcome.UNHEALTHY, reason="down"),
        HealthCheck(HealthOutcome.UNABLE_TO_REPORT, detail=HealthDetail.HEALTH_CHECK_TIMEOUT),
        HealthCheck(HealthOutcome.NOT_RUN),
    ):
        yield (
            PluginCheck(point, (_ENTRY,), compatibility=_compatibility(point), health=health),
            False,
        )
    healthy = HealthCheck(HealthOutcome.HEALTHY)
    yield PluginCheck(point, (_ENTRY,), compatibility=_compatibility(point), health=healthy), True


@pytest.mark.parametrize(
    ("point", "tier"),
    [(p, t) for p in P for t in PAID_TIERS if plugin_class(p, t) is PluginClass.SECURITY_CRITICAL],
)
def test_a_security_critical_point_never_falls_back_to_its_core_default(point, tier):
    for check, disabled in _failing_checks(point):
        outcome = decide_point(plugin_class(point, tier), check, disabled=disabled)
        assert outcome.outcome is StartOutcome.REFUSE, (check, disabled)


# AC-9: rows 13 to 17 for each optional point start the host, don't use a
# failing plug-in, and log a status entry (O-1, O-2, O-4; CT-30).


@pytest.mark.parametrize(("point", "tier"), OPTIONAL)
@pytest.mark.parametrize("row", range(13, 18))
def test_optional_rows_13_to_17_start_with_a_status_entry(site, row, point, tier, caplog):
    caplog.set_level(logging.INFO, logger="guardian.shared.plugins.startup")
    expected, reason, calls = StartOutcome.CORE_DEFAULT, None, 0
    module = None
    if row == 13:
        reason = RegistryReason.NOT_INSTALLED.value
    elif row == 14:
        module, reason = _install_broken(site, point), RegistryReason.LOAD_FAILED.value
    elif row == 15:
        module = _install(site, point, api_version="9")
        reason = CompatibilityReason.API_VERSION_UNSUPPORTED.value
    elif row == 16:
        module, reason, calls = _install(site, point, health=UNHEALTHY), "unhealthy", 1
    else:
        module, expected, calls = _install(site, point), StartOutcome.ACTIVE, 1
    outcome = _only(site, point, tier)
    assert outcome.outcome is expected and outcome.reason == reason
    assert outcome.plugin_class is PluginClass.OPTIONAL
    assert _calls(*([module] if module else [])) == calls
    line = f"plug-in point {point.value}: {expected.value}"
    assert line in _messages(caplog)
    if module:
        plugin_id = "broken" if row == 14 else "fake"
        assert f"plugin_id={plugin_id}" in _messages(caplog)
    if reason:
        assert f"reason={reason}" in _messages(caplog)


def test_the_status_entry_names_the_providing_distribution(site, caplog):
    caplog.set_level(logging.INFO, logger="guardian.shared.plugins.startup")
    _install(site, P.MEMORY_PROVIDER)
    outcome = _only(site, P.MEMORY_PROVIDER, Tier.PROFESSIONAL)
    (provenance,) = outcome.provenance
    assert provenance.startswith("hera-fake-") and provenance.endswith(" 1.0.0")
    assert outcome.capabilities == {"core"}
    assert "from=hera-fake-" in _messages(caplog)


# AC-10: the evolution engine below Enterprise is never active (C-5; S1-03d EV-12).


@pytest.mark.parametrize("tier", [Tier.COMMUNITY, Tier.PROFESSIONAL])
def test_an_evolution_engine_below_enterprise_is_never_active(site, tier):
    module = _install(site, P.EVOLUTION_ENGINE)
    outcome = _only(site, P.EVOLUTION_ENGINE, tier)
    assert outcome.outcome is StartOutcome.CORE_DEFAULT
    assert outcome.reason == CompatibilityReason.WRONG_TIER.value
    assert module not in sys.modules  # no plug-in code ran


def test_an_evolution_engine_at_enterprise_is_disabled_by_default(site):
    module = _install(site, P.EVOLUTION_ENGINE)
    outcome = _only(site, P.EVOLUTION_ENGINE, Tier.ENTERPRISE, disabled=DEFAULT_DISABLED)
    assert outcome.outcome is StartOutcome.DISABLED and _calls(module) == 0


# CT-28 (5): Community, no licence.


@pytest.mark.parametrize("point", SC_POINTS)
def test_an_installed_step_gate_or_data_proxy_at_community_refuses(site, point):
    module = _install(site, point)
    with pytest.raises(PluginStartRefused) as refused:
        _run(site, point, Tier.COMMUNITY)
    assert refused.value.outcomes[0].reason == LICENCE_REQUIRED
    assert module not in sys.modules


@pytest.mark.parametrize("point", SC_POINTS)
def test_community_without_a_plug_in_starts_with_core_defaults(site, point):
    outcome = _only(site, point, Tier.COMMUNITY)
    assert outcome.outcome is StartOutcome.CORE_DEFAULT
    assert outcome.reason == RegistryReason.NOT_INSTALLED.value


@pytest.mark.parametrize("point", [P.RUNNER_POOL, P.TRACE_EXPORTER, P.MEMORY_PROVIDER])
def test_a_paid_optional_plug_in_at_community_keeps_the_core_default(site, point, caplog):
    tiers = "frozenset({Tier.PROFESSIONAL, Tier.ENTERPRISE})"
    module = _install(site, point, tiers=tiers)
    outcome = _only(site, point, Tier.COMMUNITY)
    assert outcome.outcome is StartOutcome.CORE_DEFAULT
    assert outcome.reason == CompatibilityReason.WRONG_TIER.value
    assert _calls(module) == 0
    assert f"plug-in point {point.value}: core_default" in _messages(caplog)


# Tenancy (CT-30 U2-2 to U2-4).


def test_tenancy_is_security_critical_at_enterprise(site):
    with pytest.raises(PluginStartRefused) as refused:
        _run(site, P.TENANCY, Tier.ENTERPRISE)
    assert refused.value.outcomes[0].plugin_class is PluginClass.SECURITY_CRITICAL


def test_tenancy_is_optional_at_professional(site):
    _install(site, P.TENANCY, health=UNHEALTHY)
    outcome = _only(site, P.TENANCY, Tier.PROFESSIONAL)
    assert outcome.plugin_class is PluginClass.OPTIONAL
    assert outcome.outcome is StartOutcome.CORE_DEFAULT


def test_a_tenancy_plug_in_at_community_is_wrong_tier(site):
    module = _install(site, P.TENANCY)
    outcome = _only(site, P.TENANCY, Tier.COMMUNITY)
    assert outcome.outcome is StartOutcome.CORE_DEFAULT
    assert outcome.reason == CompatibilityReason.WRONG_TIER.value
    assert module not in sys.modules


# EV-11 / O-5: disabled.


def test_a_disabled_compatible_plug_in_is_disabled_with_no_health_call(site, caplog):
    caplog.set_level(logging.INFO, logger="guardian.shared.plugins.startup")
    module = _install(site, P.MEMORY_PROVIDER)
    outcome = _only(site, P.MEMORY_PROVIDER, Tier.PROFESSIONAL, disabled={P.MEMORY_PROVIDER})
    assert outcome.outcome is StartOutcome.DISABLED and _calls(module) == 0
    assert "plug-in point memory_provider: disabled" in _messages(caplog)


def test_a_disabled_incompatible_plug_in_is_reported_incompatible(site):
    _install(site, P.MEMORY_PROVIDER, api_version="9")
    outcome = _only(site, P.MEMORY_PROVIDER, Tier.PROFESSIONAL, disabled={P.MEMORY_PROVIDER})
    assert outcome.outcome is StartOutcome.CORE_DEFAULT


def test_a_security_critical_point_configured_off_refuses(site):
    module = _install(site, P.STEP_GATE)
    with pytest.raises(PluginStartRefused):
        _run(site, P.STEP_GATE, Tier.PROFESSIONAL, disabled={P.STEP_GATE})
    assert _calls(module) == 0


# CT-48 (D-1): two installed names are ambiguous even if only one is compatible.


def test_one_compatible_and_one_incompatible_security_critical_plug_in_refuse(site):
    good = _install(site, P.DATA_PROXY, "good")
    bad = _install(site, P.DATA_PROXY, "bad", api_version="9")
    with pytest.raises(PluginStartRefused) as refused:
        _run(site, P.DATA_PROXY, Tier.ENTERPRISE)
    outcome = refused.value.outcomes[0]
    assert outcome.reason == RegistryReason.AMBIGUOUS_PROVIDER.value
    assert outcome.plugin_ids == ("bad", "good")
    assert good not in sys.modules and bad not in sys.modules


def test_one_compatible_and_one_incompatible_optional_plug_in_keep_the_default(site, caplog):
    _install(site, P.MEMORY_PROVIDER, "good")
    _install(site, P.MEMORY_PROVIDER, "bad", api_version="9")
    outcome = _only(site, P.MEMORY_PROVIDER, Tier.PROFESSIONAL)
    assert outcome.outcome is StartOutcome.CORE_DEFAULT
    assert outcome.reason == RegistryReason.AMBIGUOUS_PROVIDER.value
    assert "plugin_id=bad,good" in _messages(caplog)


# S1-05 AC-11 (EP-8): identical entry-point names.


def _duplicate(root: Path, point: PluginPoint) -> str:
    module = _install(root, point)
    _dist(root, "hera-other", "1.0.0", {f"{point.value}.fake": f"{module}:plugin"})
    return module


def test_identical_names_refuse_for_a_security_critical_point(site):
    _duplicate(site, P.STEP_GATE)
    with pytest.raises(PluginStartRefused) as refused:
        _run(site, P.STEP_GATE, Tier.PROFESSIONAL)
    assert refused.value.outcomes[0].reason == RegistryReason.DUPLICATE_ENTRY_POINT.value


def test_identical_names_leave_an_optional_point_on_its_default(site, caplog):
    _duplicate(site, P.TRACE_EXPORTER)
    outcome = _only(site, P.TRACE_EXPORTER, Tier.ENTERPRISE)
    assert outcome.outcome is StartOutcome.CORE_DEFAULT
    assert outcome.reason == RegistryReason.DUPLICATE_ENTRY_POINT.value
    assert "reason=duplicate_entry_point" in _messages(caplog)


# S1-05 AC-10 (V-6, CT-50).


def _package(root: Path, name: str, version: str) -> None:
    _dist(root, name, version, {})


def test_mixed_core_and_gateway_versions_refuse_naming_both(tmp_path):
    _package(tmp_path, "hera-core", "1.0.0")
    _package(tmp_path, "hera-gateway", "1.0.1")
    with pytest.raises(PackageVersionMismatch) as refused:
        check_package_versions([str(tmp_path)])
    assert "hera-gateway 1.0.1" in str(refused.value) and "hera-core 1.0.0" in str(refused.value)


def test_a_fleet_without_core_refuses(tmp_path):
    _package(tmp_path, "hera-fleet", "1.0.0")
    with pytest.raises(PackageVersionMismatch, match="hera-fleet 1.0.0 is installed without"):
        check_package_versions([str(tmp_path)])


def test_matching_versions_pass(tmp_path):
    for name in ("hera-core", "hera-gateway", "hera-fleet"):
        _package(tmp_path, name, "1.0.0")
    check_package_versions([str(tmp_path)])


def test_none_of_the_three_passes(tmp_path):
    _package(tmp_path, "guardian-demo", "1.0.0")
    check_package_versions([str(tmp_path)])


def test_the_hook_runs_v6_before_anything_else(tmp_path):
    _package(tmp_path, "hera-gateway", "1.0.0")
    hook = make_startup_hook(path=[str(tmp_path)])
    with pytest.raises(PackageVersionMismatch):
        hook()


# AC-13 (H-5) and the production hook before S2-18 (CT-49).


def test_install_lifecycle_registers_the_plugin_hook_between_guard_and_sweeper():
    app = FastAPI()
    sse_response.install_lifecycle(app)
    first, hook, last = app.router.on_startup
    assert first is check_acs_configuration and last is start_anonymous_sweeper
    assert hook.__name__ == "check_plugins_at_startup"


@pytest.mark.parametrize("path", ["guardian/query_api/service.py", "guardian/auth_api/service.py"])
def test_neither_service_module_registers_a_startup_hook(path):
    text = (REPO / path).read_text(encoding="utf-8")
    for marker in ("on_startup", "add_event_handler", "lifespan", "on_event"):
        assert marker not in text


def test_the_production_hook_skips_the_point_checks_and_says_so(caplog):
    caplog.set_level(logging.INFO, logger="guardian.shared.plugins.startup")
    assert make_startup_hook()() is None
    assert "plug-in point checks didn't run" in _messages(caplog)


def _app(monkeypatch, hook) -> FastAPI:
    monkeypatch.setattr(sse_response, "check_acs_configuration", lambda: None)
    monkeypatch.setattr(sse_response, "start_anonymous_sweeper", lambda: None)
    monkeypatch.setattr(sse_response, "stop_anonymous_sweeper", lambda: None)
    app = FastAPI()
    app.get("/ping")(lambda: {"ok": True})
    sse_response.install_lifecycle(app, plugin_checks=hook)
    return app


def test_a_refusing_point_stops_the_app_starting(site, monkeypatch):
    hook = make_startup_hook(
        tier_provider=lambda: Tier.PROFESSIONAL, specs=[_spec(P.STEP_GATE)], path=[str(site)]
    )
    with pytest.raises(PluginStartRefused):
        with TestClient(_app(monkeypatch, hook)):
            pass


def test_a_healthy_step_gate_lets_the_app_start(site, monkeypatch):
    _install(site, P.STEP_GATE)
    hook = make_startup_hook(
        tier_provider=lambda: Tier.PROFESSIONAL, specs=[_spec(P.STEP_GATE)], path=[str(site)]
    )
    with TestClient(_app(monkeypatch, hook)) as client:
        assert client.get("/ping").json() == {"ok": True}


# AC-14: no secret in an outcome, status line, log record or refusal.


@pytest.mark.parametrize("health", [RAISES, INVALID])
def test_a_planted_secret_never_reaches_status_or_refusal(site, health, caplog):
    caplog.set_level(logging.DEBUG)
    _install(site, P.STEP_GATE, health=health)
    _install(site, P.MEMORY_PROVIDER, health=health)
    _install_broken(site, P.RUNNER_POOL)
    specs = [_spec(P.STEP_GATE), _spec(P.MEMORY_PROVIDER), _spec(P.RUNNER_POOL)]
    with pytest.raises(PluginStartRefused) as refused:
        run_startup_checks(discover([str(site)]), specs, Tier.PROFESSIONAL, bound_ms=1_000)
    assert SECRET not in str(refused.value)
    for outcome in refused.value.outcomes:
        assert SECRET not in repr(outcome)
    assert SECRET not in _messages(caplog)
    assert "plug-in point memory_provider: core_default" in _messages(caplog)
    assert "plug-in point runner_pool: core_default" in _messages(caplog)


# The class table (S1-03a §7.1; CT-14, CT-28 (5), CT-30).


def test_the_class_table():
    c, o, s = PluginClass.UNLICENSED, PluginClass.OPTIONAL, PluginClass.SECURITY_CRITICAL
    n = PluginClass.NOT_AT_TIER
    expected = {
        P.STEP_GATE: (c, s, s),
        P.DATA_PROXY: (c, s, s),
        P.TENANCY: (n, o, s),
        P.RUNNER_POOL: (o, o, o),
        P.TRACE_EXPORTER: (o, o, o),
        P.MEMORY_PROVIDER: (o, o, o),
        P.COMPLIANCE_PACK: (o, o, o),
        P.EVOLUTION_ENGINE: (n, n, o),
    }
    for point, classes in expected.items():
        assert tuple(plugin_class(point, t) for t in Tier) == classes


def test_invalid_inputs_raise(site):
    with pytest.raises(TypeError):
        plugin_class("step_gate", Tier.COMMUNITY)
    with pytest.raises(TypeError):
        run_startup_checks(discover([str(site)]), [], "professional")
    with pytest.raises(ValueError):
        run_startup_checks(discover([str(site)]), [_spec(P.TENANCY)] * 2, Tier.ENTERPRISE)


# Boundary: the new modules load no gateway or fleet module (S2-01).
