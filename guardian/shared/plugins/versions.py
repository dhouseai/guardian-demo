# component: shared_plugins
# role: package_version_check
# consumes: none
# produces: CORE_DISTRIBUTION, COMPANION_DISTRIBUTIONS, PackageVersionMismatch,
#           check_package_versions
# db_role: none

"""The same-version check at start-up (roadmap S2-03b; S1-05 V-4 (b), V-6,
AC-10; CT-50).

hera-gateway and hera-fleet run only with hera-core at their own version. A
companion installed without hera-core, or at a different version, refuses
to start, naming both versions. Nothing installed of the three (this
repository, which installs as guardian-demo) passes.

Versions are read from installed distribution metadata: the first
distribution of each name on the path, as importlib.metadata resolves it.
The namespace collision check (N-5) is S2-21's (CT-50).
"""

from collections.abc import Sequence
from importlib.metadata import distributions

CORE_DISTRIBUTION = "hera-core"
COMPANION_DISTRIBUTIONS = ("hera-gateway", "hera-fleet")


class PackageVersionMismatch(RuntimeError):
    """V-6: the process must not start."""


def _version(name: str, path: list[str] | None) -> str | None:
    found = distributions(name=name) if path is None else distributions(name=name, path=path)
    dist = next(iter(found), None)
    return None if dist is None else dist.version


def check_package_versions(path: Sequence[str] | None = None) -> None:
    """Raise PackageVersionMismatch naming every mismatch; return otherwise."""
    search = None if path is None else list(path)
    core = _version(CORE_DISTRIBUTION, search)
    problems = []
    for name in COMPANION_DISTRIBUTIONS:
        version = _version(name, search)
        if version is None or version == core:
            continue
        if core is None:
            problems.append(f"{name} {version} is installed without {CORE_DISTRIBUTION}")
        else:
            problems.append(f"{name} {version} differs from {CORE_DISTRIBUTION} {core}")
    if problems:
        raise PackageVersionMismatch("Refusing to start (V-6): " + "; ".join(problems))
