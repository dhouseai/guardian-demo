# component: shared_plugins
# role: plugin_registry
# consumes: guardian/shared/plugins/declaration.py
# produces: PluginEntry, DiscoveryProblem, RegistryReason, PluginLookupError,
#           PluginRegistry, discover
# db_role: none

"""Plug-in discovery and typed lookup (roadmap S2-02; S1-05 EP-1 to EP-10;
S1-03a states 1 and 2, U-6; CT-44).

discover() reads the `hera.plugins` entry points from installed distribution
metadata. It imports nothing: an entry point's module is imported only when
lookup() asks for its point. Core never names a gateway or fleet module; the
installed metadata does (EP-5: core registers nothing).

Each discover() call returns a new PluginRegistry; there is no module-level
state. discover() reads importlib.metadata's view of the path, which caches
each directory's listing by its modification time, so a distribution installed
into a directory already read may not be seen until the process restarts. The
host discovers once, at start-up.

Within one registry a successfully loaded plug-in is loaded once, and
repeated lookups return the same object. A failed load isn't remembered, so
the next lookup tries again and fails the same way.

lookup(point, interface) returns the point's one plug-in, typed as interface,
or raises PluginLookupError with one RegistryReason:
- not_installed: no entry point names the point (EP-7);
- duplicate_entry_point: two entry points with the same name (EP-8);
- ambiguous_provider: two or more names for the point. The registry never
  picks one, for any point (S1-03a S-3, O-6; U-6: none is used);
- load_failed: importing the reference raised (EP-9). The message names the
  exception's type only, not its text, which may carry secrets (S-4, O-4);
  the exception is chained for the caller;
- declaration_missing / declaration_malformed: no `hera_plugin` attribute,
  one that isn't a PluginDeclaration, or one whose point or plugin_id differs
  from the entry-point name (EP-4);
- interface_mismatch: the object isn't an instance of interface (a class or a
  runtime-checkable Protocol).

Names outside the grammar, or for a point that isn't one of the eight, are
kept in problems, never matched to a point. What the host does with any of
these outcomes is S2-03's and S2-03b's.
"""

import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import Distribution, EntryPoint, distributions
from typing import TypeVar

from guardian.shared.plugins.declaration import (
    DECLARATION_ATTRIBUTE,
    ENTRY_POINT_GROUP,
    EntryPointNameError,
    PluginDeclaration,
    PluginPoint,
    parse_entry_point_name,
)

T = TypeVar("T")


class RegistryReason(StrEnum):
    NOT_INSTALLED = "not_installed"
    DUPLICATE_ENTRY_POINT = "duplicate_entry_point"
    AMBIGUOUS_PROVIDER = "ambiguous_provider"
    LOAD_FAILED = "load_failed"
    DECLARATION_MISSING = "declaration_missing"
    DECLARATION_MALFORMED = "declaration_malformed"
    INTERFACE_MISMATCH = "interface_mismatch"


@dataclass(frozen=True)
class PluginEntry:
    """One `hera.plugins` entry point, with its provenance (EP-10, A-3)."""

    name: str
    point: PluginPoint
    plugin_id: str
    value: str
    distribution: str | None
    distribution_version: str | None

    def describe(self) -> str:
        source = f"{self.distribution} {self.distribution_version}" if self.distribution else "?"
        return f"{self.name} = {self.value} ({source})"


@dataclass(frozen=True)
class DiscoveryProblem:
    """An entry point that names no known point: `entry_point_name_invalid`
    or `unknown_point`."""

    name: str
    value: str
    reason: str
    distribution: str | None


class PluginLookupError(Exception):
    def __init__(
        self,
        reason: RegistryReason,
        point: PluginPoint,
        entries: tuple[PluginEntry, ...] = (),
        detail: str = "",
    ) -> None:
        listed = "; ".join(entry.describe() for entry in entries)
        message = f"plug-in point {point.value}: {reason.value}"
        if listed:
            message += f" [{listed}]"
        if detail:
            message += f": {detail}"
        super().__init__(message)
        self.reason = reason
        self.point = point
        self.entries = entries
        self.detail = detail


class PluginRegistry:
    def __init__(
        self,
        found: Iterable[tuple[EntryPoint, PluginEntry]],
        problems: Iterable[DiscoveryProblem] = (),
    ) -> None:
        by_point: dict[PluginPoint, list[tuple[EntryPoint, PluginEntry]]] = {}
        for entry_point, entry in found:
            by_point.setdefault(entry.point, []).append((entry_point, entry))
        self._by_point = {
            point: tuple(sorted(pairs, key=lambda pair: _sort_key(pair[1])))
            for point, pairs in by_point.items()
        }
        self._problems = tuple(sorted(problems, key=lambda p: (p.name, p.distribution or "")))
        self._loaded: dict[PluginEntry, object] = {}

    @property
    def problems(self) -> tuple[DiscoveryProblem, ...]:
        return self._problems

    def entries(self, point: PluginPoint) -> tuple[PluginEntry, ...]:
        """The point's entry points, without loading any of them."""
        return tuple(entry for _, entry in self._by_point.get(point, ()))

    def lookup(self, point: PluginPoint, interface: type[T]) -> T:
        found = self._by_point.get(point, ())
        entries = tuple(entry for _, entry in found)
        if not found:
            raise PluginLookupError(RegistryReason.NOT_INSTALLED, point)
        if len(found) > 1:
            names = {entry.name for entry in entries}
            reason = (
                RegistryReason.DUPLICATE_ENTRY_POINT
                if len(names) < len(entries)
                else RegistryReason.AMBIGUOUS_PROVIDER
            )
            raise PluginLookupError(reason, point, entries)
        entry_point, entry = found[0]
        plugin = self._load(entry_point, entry)
        if not isinstance(plugin, interface):
            raise PluginLookupError(
                RegistryReason.INTERFACE_MISMATCH,
                point,
                entries,
                f"{type(plugin).__name__} is not {interface.__name__}",
            )
        return plugin

    def _load(self, entry_point: EntryPoint, entry: PluginEntry) -> object:
        if entry in self._loaded:
            return self._loaded[entry]
        try:
            plugin = entry_point.load()
        except Exception as exc:
            raise PluginLookupError(
                RegistryReason.LOAD_FAILED, entry.point, (entry,), type(exc).__name__
            ) from exc
        _check_declaration(plugin, entry)
        self._loaded[entry] = plugin
        return plugin


def _check_declaration(plugin: object, entry: PluginEntry) -> None:
    declaration = getattr(plugin, DECLARATION_ATTRIBUTE, None)
    if declaration is None:
        raise PluginLookupError(
            RegistryReason.DECLARATION_MISSING, entry.point, (entry,), DECLARATION_ATTRIBUTE
        )
    if not isinstance(declaration, PluginDeclaration):
        detail = f"{DECLARATION_ATTRIBUTE} is {type(declaration).__name__}"
    elif declaration.point != entry.point or declaration.plugin_id != entry.plugin_id:
        detail = f"declares {declaration.point}.{declaration.plugin_id}"
    else:
        return
    raise PluginLookupError(RegistryReason.DECLARATION_MALFORMED, entry.point, (entry,), detail)


def _sort_key(entry: PluginEntry) -> tuple[str, str, str]:
    return entry.name, entry.distribution or "", entry.value


def _normalised(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _unique(found: Iterable[Distribution]) -> Iterable[Distribution]:
    """The first distribution of each name on the path, as importlib.metadata's
    own entry_points() keeps it: a shadowed copy isn't a second provider."""
    seen: set[str] = set()
    for dist in found:
        name = dist.name
        if name is not None:
            if _normalised(name) in seen:
                continue
            seen.add(_normalised(name))
        yield dist


def discover(path: Sequence[str] | None = None) -> PluginRegistry:
    """Read `hera.plugins` from the distributions on path (default sys.path)."""
    found: list[tuple[EntryPoint, PluginEntry]] = []
    problems: list[DiscoveryProblem] = []
    for dist in _unique(distributions(path=list(sys.path if path is None else path))):
        for entry_point in dist.entry_points.select(group=ENTRY_POINT_GROUP):
            try:
                point, plugin_id = parse_entry_point_name(entry_point.name)
            except EntryPointNameError as exc:
                problems.append(
                    DiscoveryProblem(entry_point.name, entry_point.value, exc.reason, dist.name)
                )
                continue
            entry = PluginEntry(
                entry_point.name, point, plugin_id, entry_point.value, dist.name, dist.version
            )
            found.append((entry_point, entry))
    return PluginRegistry(found, problems)
