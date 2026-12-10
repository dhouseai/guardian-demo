# component: package_check
# role: package_metadata_check
# consumes: a folder holding the sdist and the wheel `python -m build` wrote; guardian/
# produces: exit 0 and a listing if both are as expected, else exit 1 with each problem
# db_role: none

"""Check the check-only build (D-5b, R-74): nothing is published, and the repository
runs from a checkout (some modules find `specification/` and `memory/` beside
`guardian/`), so this only shows that `pyproject.toml` builds what it says.

    python -I tools/package/check.py DIST

DIST must hold exactly one `guardian_demo-<version>.tar.gz` and one
`guardian_demo-<version>-py3-none-any.whl`. Both carry core metadata 2.4 or later with
`License-Expression: Apache-2.0` and `License-File` entries for `LICENSE` and `NOTICE`.
The wheel holds every `.py` file under the checkout's `guardian/`, the two licence
files, and nothing outside `guardian/` and its `.dist-info`, so no `tests`, `playground`
or `specification`. The other files it holds are listed, not checked. Standard library
only."""

import email.parser
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
NAME = "guardian_demo"
LICENCES = ["LICENSE", "NOTICE"]


def metadata_problems(text: str, where: str) -> list:
    meta = email.parser.HeaderParser().parsestr(text)
    problems = []
    version = tuple(int(p) for p in meta.get("Metadata-Version", "0").split("."))
    if version < (2, 4):
        problems.append(f"{where}: Metadata-Version {meta.get('Metadata-Version')} < 2.4")
    if meta.get("License-Expression") != "Apache-2.0":
        problems.append(f"{where}: License-Expression is {meta.get('License-Expression')!r}")
    if sorted(meta.get_all("License-File") or []) != LICENCES:
        problems.append(f"{where}: License-File is {meta.get_all('License-File')}")
    return problems


def modules(root: Path) -> set:
    """The paths, from root, of the .py files under root/guardian."""
    return {p.relative_to(root).as_posix() for p in (root / "guardian").rglob("*.py")}


def wheel_problems(path: Path, expected: set) -> list:
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        info = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(info) != 1:
            return [f"{path.name}: {len(info)} METADATA files"]
        problems = metadata_problems(wheel.read(info[0]).decode("utf-8"), path.name)
    dist_info = info[0].split("/")[0]
    outside = sorted({n.split("/")[0] for n in names} - {"guardian", dist_info})
    if outside:
        problems.append(f"{path.name}: holds {outside} besides guardian/")
    found = {n for n in names if n.startswith("guardian/") and n.endswith(".py")}
    if found != expected:
        problems.append(f"{path.name}: missing {sorted(expected - found)}, "
                        f"extra {sorted(found - expected)}")
    for name in LICENCES:
        if f"{dist_info}/licenses/{name}" not in names:
            problems.append(f"{path.name}: no {dist_info}/licenses/{name}")
    return problems


def sdist_problems(path: Path) -> tuple:
    """(problems, the sdist's member names)."""
    with tarfile.open(path, "r:gz") as sdist:
        members = sorted(m.name for m in sdist.getmembers() if m.isfile())
        top = path.name[: -len(".tar.gz")]
        if f"{top}/PKG-INFO" not in members:
            return [f"{path.name}: no {top}/PKG-INFO"], members
        text = sdist.extractfile(f"{top}/PKG-INFO").read().decode("utf-8")
    return metadata_problems(text, f"{path.name} PKG-INFO"), members


def check(dist: Path, root: Path = ROOT) -> tuple:
    """(problems, summary lines)."""
    sdists = sorted(dist.glob(f"{NAME}-*.tar.gz"))
    wheels = sorted(dist.glob(f"{NAME}-*-py3-none-any.whl"))
    if len(sdists) != 1 or len(wheels) != 1 or len(list(dist.iterdir())) != 2:
        return [f"{dist} holds {sorted(p.name for p in dist.iterdir())}, not one sdist "
                "and one wheel"], []
    expected = modules(root)
    problems = wheel_problems(wheels[0], expected)
    more, members = sdist_problems(sdists[0])
    problems += more
    with zipfile.ZipFile(wheels[0]) as wheel:
        data = sorted(n for n in wheel.namelist()
                      if n.startswith("guardian/") and not n.endswith(".py"))
    tops = sorted({m.split("/")[1] for m in members if m.count("/") >= 1})
    packages = {m.rsplit("/", 1)[0] for m in expected if m.endswith("/__init__.py")}
    summary = [f"wheel {wheels[0].name}: {len(expected)} .py files in {len(packages)} "
               f"packages; other files {data}",
               f"sdist {sdists[0].name}: {len(members)} files; top level {tops}"]
    return problems, summary


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -I tools/package/check.py DIST", file=sys.stderr)
        return 2
    try:
        problems, summary = check(Path(args[0]))
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile) as exc:
        problems, summary = [f"{type(exc).__name__}: {exc}"], []
    for line in summary:
        print(line)
    for problem in problems:
        print(f"PACKAGE CHECK FAILED: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
