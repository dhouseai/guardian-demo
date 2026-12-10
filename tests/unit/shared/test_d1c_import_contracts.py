# component: d1c_test_suite
# role: import_contract_verification
# consumes: pyproject.toml ([tool.importlinter]), guardian/
# produces: pytest_d1c_import_contract_results
# db_role: none

"""D-1c: the import contracts, with no ignores (three, and D-3b's fourth for the
browser mode).

Based on the original project's import-contract test (S2-01).
lint-imports prints box-drawing characters, so its output is read as UTF-8 whatever
the console's code page is.
"""

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
NAMES = [
    "The Guardian stands alone",
    "The wire code doesn't depend on the server",
    "The plug-in core doesn't know the Guardian",
    "The browser mode uses no server and no client",
]


def contracts() -> list:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["tool"]["importlinter"]["contracts"]


def children(package: Path, prefix: str) -> set:
    names = {f"{prefix}.{p.stem}" for p in package.glob("*.py") if p.stem != "__init__"}
    return names | {f"{prefix}.{p.parent.name}" for p in package.glob("*/__init__.py")}


def test_the_contracts_have_no_ignores_and_lint_imports_keeps_them():
    assert [c["name"] for c in contracts()] == NAMES
    assert all("ignore_imports" not in c for c in contracts())
    linter = shutil.which("lint-imports", path=str(Path(sys.executable).parent))
    if linter is None:
        pytest.skip("lint-imports isn't installed in this environment")
    result = subprocess.run(
        [linter, "--no-cache"], cwd=REPO, capture_output=True, encoding="utf-8"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 kept, 0 broken" in result.stdout


def test_the_guardian_contract_forbids_every_other_guardian_module():
    root = REPO / "guardian"
    expected = children(root, "guardian") | children(root / "shared", "guardian.shared")
    expected -= {"guardian.acs_guardian", "guardian.shared", "guardian.shared.acs"}
    assert set(contracts()[0]["forbidden_modules"]) == expected
