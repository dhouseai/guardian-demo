# component: tier_split_test_suite
# role: s2_02_plugin_registry
# consumes: guardian/shared/plugins/declaration.py, guardian/shared/plugins/registry.py,
#           pyproject.toml ([project.entry-points])
# produces: pytest_results
# db_role: none

"""S2-02: the plug-in registry (roadmap S2-02; S1-05 EP-1 to EP-10, AC-3, AC-11;
S1-03a A-1, A-6, U-3, U-6; CT-44). Every plug-in here is a fake distribution
written to tmp_path, so nothing installed on the machine takes part."""

import itertools
import sys
import tomllib
from pathlib import Path
from typing import Protocol, runtime_checkable

import pytest

from guardian.shared.plugins.declaration import (
    PluginPoint,
    is_well_formed_api_version,
    parse_entry_point_name,
)
from guardian.shared.plugins.registry import PluginLookupError, RegistryReason, discover

REPO = Path(__file__).resolve().parents[3]
_ids = itertools.count()

PLUGIN_SOURCE = """\
from guardian.shared.plugins.declaration import PluginDeclaration, PluginPoint, Tier

class _Plugin:
    def remember(self, text):
        return text

good = _Plugin()
good.hera_plugin = PluginDeclaration(
    PluginPoint.MEMORY_PROVIDER, "fake", 1, frozenset({Tier.COMMUNITY}), frozenset()
)
undeclared = _Plugin()
wrong_type = _Plugin()
wrong_type.hera_plugin = {"point": "memory_provider", "plugin_id": "fake"}
other_id = _Plugin()
other_id.hera_plugin = PluginDeclaration(
    PluginPoint.MEMORY_PROVIDER, "other", 1, frozenset({Tier.COMMUNITY}), frozenset()
)

class _NotMemory:
    hera_plugin = good.hera_plugin

not_memory = _NotMemory()
"""


@runtime_checkable
class MemoryLike(Protocol):
    def remember(self, text: str) -> str: ...


def _module(root: Path, source: str = PLUGIN_SOURCE) -> str:
    name = f"s2_02_fake_plugin_{next(_ids)}"
    (root / f"{name}.py").write_text(source, encoding="utf-8")
    return name


def _dist(root: Path, name: str, entries: dict[str, str], group: str = "hera.plugins") -> None:
    info = root / f"{name.replace('-', '_')}-1.2.3.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.2.3\n", encoding="utf-8"
    )
    lines = [f"[{group}]"] + [f"{key} = {value}" for key, value in entries.items()]
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A directory holding fake modules and distributions, importable."""
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def _reason(registry, point=PluginPoint.MEMORY_PROVIDER) -> PluginLookupError:
    with pytest.raises(PluginLookupError) as caught:
        registry.lookup(point, MemoryLike)
    return caught.value


# 1, 2: discovery from hera.plugins, provenance, lazy import, typed lookup


def test_discovers_entry_point_with_provenance_without_importing(site):
    module = _module(site)
    _dist(site, "hera-fake", {"memory_provider.fake": f"{module}:good"})
    _dist(site, "other-group", {"memory_provider.elsewhere": f"{module}:good"}, group="x.y")

    registry = discover([str(site)])

    (entry,) = registry.entries(PluginPoint.MEMORY_PROVIDER)
    assert (entry.name, entry.plugin_id, entry.value) == (
        "memory_provider.fake",
        "fake",
        f"{module}:good",
    )
    assert (entry.distribution, entry.distribution_version) == ("hera-fake", "1.2.3")
    assert module not in sys.modules
    assert registry.problems == ()


def test_lookup_returns_typed_plugin_and_repeats_without_reloading(site):
    module = _module(site)
    _dist(site, "hera-fake", {"memory_provider.fake": f"{module}:good"})
    registry = discover([str(site)])

    plugin = registry.lookup(PluginPoint.MEMORY_PROVIDER, MemoryLike)

    assert isinstance(plugin, MemoryLike)
    assert plugin.remember("x") == "x"
    assert registry.lookup(PluginPoint.MEMORY_PROVIDER, MemoryLike) is plugin
    assert plugin is sys.modules[module].good


def test_default_path_is_sys_path(site):
    module = _module(site)
    _dist(site, "hera-fake", {"memory_provider.fake": f"{module}:good"})

    assert discover().lookup(PluginPoint.MEMORY_PROVIDER, MemoryLike) is not None


# 3, 7: missing and empty


def test_empty_discovery_and_missing_point(tmp_path):
    registry = discover([str(tmp_path)])

    for point in PluginPoint:
        assert registry.entries(point) == ()
        assert _reason(registry, point).reason is RegistryReason.NOT_INSTALLED
    assert registry.problems == ()


def test_missing_point_with_others_installed(site):
    module = _module(site)
    _dist(site, "hera-fake", {"memory_provider.fake": f"{module}:good"})

    error = _reason(discover([str(site)]), PluginPoint.STEP_GATE)

    assert error.reason is RegistryReason.NOT_INSTALLED
    assert "step_gate" in str(error)


def test_each_discover_is_independent(site):
    empty, installed = site / "empty", site / "installed"
    empty.mkdir()
    installed.mkdir()
    module = _module(site)
    _dist(installed, "hera-fake", {"memory_provider.fake": f"{module}:good"})

    first = discover([str(empty)])
    second = discover([str(installed)])
    third = discover([str(installed)])
    plugin = second.lookup(PluginPoint.MEMORY_PROVIDER, MemoryLike)

    assert first.entries(PluginPoint.MEMORY_PROVIDER) == ()
    assert _reason(first).reason is RegistryReason.NOT_INSTALLED
    assert third.entries(PluginPoint.MEMORY_PROVIDER) == second.entries(PluginPoint.MEMORY_PROVIDER)
    assert third.lookup(PluginPoint.MEMORY_PROVIDER, MemoryLike) is plugin


# 4: duplicates (EP-8, AC-11) and two providers for one point (S-3, O-6, U-6)


def test_identical_names_are_duplicate_and_nothing_is_loaded(site):
    module = _module(site)
    _dist(site, "hera-one", {"memory_provider.fake": f"{module}:good"})
    _dist(site, "hera-two", {"memory_provider.fake": f"{module}:good"})

    error = _reason(discover([str(site)]))

    assert error.reason is RegistryReason.DUPLICATE_ENTRY_POINT
    assert [entry.distribution for entry in error.entries] == ["hera-one", "hera-two"]
    assert "hera-one 1.2.3" in str(error) and "hera-two 1.2.3" in str(error)
    assert module not in sys.modules


def test_two_names_for_one_point_are_ambiguous_for_every_point(site):
    module = _module(site)
    _dist(site, "hera-one", {"memory_provider.fake": f"{module}:good"})
    _dist(site, "hera-two", {"memory_provider.other": f"{module}:other_id"})

    error = _reason(discover([str(site)]))

    assert error.reason is RegistryReason.AMBIGUOUS_PROVIDER
    assert [entry.name for entry in error.entries] == [
        "memory_provider.fake",
        "memory_provider.other",
    ]
    assert module not in sys.modules


def test_a_shadowed_copy_of_one_distribution_is_one_provider(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.syspath_prepend(str(first))
    module = _module(first)
    _dist(first, "hera-fake", {"memory_provider.fake": f"{module}:good"})
    _dist(second, "Hera_Fake", {"memory_provider.fake": f"{module}:good"})

    registry = discover([str(first), str(second)])

    assert len(registry.entries(PluginPoint.MEMORY_PROVIDER)) == 1


# 5: load failures (EP-9)


@pytest.mark.parametrize(
    ("source", "attribute", "exception"),
    [
        ("raise RuntimeError('token=s3cr3t')\n", "good", "RuntimeError"),
        ("x = 1\n", "missing", "AttributeError"),
    ],
)
def test_load_failure_names_entry_and_type_but_not_text(site, source, attribute, exception):
    module = _module(site, source)
    _dist(site, "hera-fake", {"memory_provider.fake": f"{module}:{attribute}"})
    registry = discover([str(site)])

    for _ in range(2):
        error = _reason(registry)
        assert error.reason is RegistryReason.LOAD_FAILED
        assert error.detail == exception
        assert type(error.__cause__).__name__ == exception
        message = str(error)
        assert "memory_provider.fake" in message and "hera-fake 1.2.3" in message
        assert f"{module}:{attribute}" in message
        assert "s3cr3t" not in message


def test_load_failure_of_a_missing_module(site):
    _dist(site, "hera-fake", {"memory_provider.fake": "s2_02_no_such_module:good"})

    error = _reason(discover([str(site)]))

    assert error.reason is RegistryReason.LOAD_FAILED
    assert error.detail == "ModuleNotFoundError"


# 6: declarations (A-1, EP-4) and the interface


@pytest.mark.parametrize(
    ("attribute", "reason", "detail"),
    [
        ("undeclared", RegistryReason.DECLARATION_MISSING, "hera_plugin"),
        ("wrong_type", RegistryReason.DECLARATION_MALFORMED, "hera_plugin is dict"),
        ("other_id", RegistryReason.DECLARATION_MALFORMED, "declares memory_provider.other"),
        ("not_memory", RegistryReason.INTERFACE_MISMATCH, "_NotMemory is not MemoryLike"),
    ],
)
def test_object_that_isnt_a_declared_plugin_of_the_interface(site, attribute, reason, detail):
    module = _module(site)
    _dist(site, "hera-fake", {"memory_provider.fake": f"{module}:{attribute}"})

    error = _reason(discover([str(site)]))

    assert error.reason is reason
    assert error.detail == detail


def test_name_is_a_locator_not_the_authority_for_the_point(site):
    module = _module(site)
    _dist(site, "hera-fake", {"tenancy.fake": f"{module}:good"})

    error = _reason(discover([str(site)]), PluginPoint.TENANCY)

    assert error.reason is RegistryReason.DECLARATION_MALFORMED
    assert error.detail == "declares memory_provider.fake"


# 9: the S1-05 grammar (EP-2, EP-3, Q-9), the API-version form (U-3), AC-3


def test_names_outside_the_grammar_are_problems_not_plugins(site):
    module = _module(site)
    _dist(
        site,
        "hera-fake",
        {
            "memory_provider": f"{module}:good",
            "memory_provider.Fake": f"{module}:good",
            "memory_provider.9fake": f"{module}:good",
            "decision_provider.fake": f"{module}:good",
        },
    )

    registry = discover([str(site)])

    assert [(p.name, p.reason) for p in registry.problems] == [
        ("decision_provider.fake", "unknown_point"),
        ("memory_provider", "entry_point_name_invalid"),
        ("memory_provider.9fake", "entry_point_name_invalid"),
        ("memory_provider.Fake", "entry_point_name_invalid"),
    ]
    assert registry.entries(PluginPoint.MEMORY_PROVIDER) == ()


def test_the_eight_points_and_the_name_grammar():
    assert [point.value for point in PluginPoint] == [
        "step_gate",
        "data_proxy",
        "runner_pool",
        "memory_provider",
        "tenancy",
        "trace_exporter",
        "compliance_pack",
        "evolution_engine",
    ]
    assert parse_entry_point_name("step_gate.acs_client_2") == (
        PluginPoint.STEP_GATE,
        "acs_client_2",
    )
    for bad in ["step_gate.", ".x", "step_gate.a.b", "step_gate.a-b", "step-gate.a"]:
        with pytest.raises(ValueError):
            parse_entry_point_name(bad)


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        (1, True),
        (7, True),
        (0, False),
        (-1, False),
        (True, False),
        ("1", False),
        (1.0, False),
        (None, False),
    ],
)
def test_api_version_is_a_positive_int(value, ok):
    assert is_well_formed_api_version(value) is ok


def test_hera_core_registers_no_plugin():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "hera.plugins" not in project.get("entry-points", {})


# 8: core discovers without importing gateway or fleet
