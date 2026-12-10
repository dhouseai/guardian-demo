# component: playground
# role: playground_runtime_fetch
# consumes: requirements-acs.txt; github.com (the Pyodide release), cdn.jsdelivr.net
#           (Pyodide's wheels), pypi.org and files.pythonhosted.org (the two PyPI wheels)
# produces: a download folder holding the core archive and the eight wheels, hash-checked
#           (with --tests, also the wheels pytest needs under Pyodide)
# db_role: none

"""Download what playground/build.py needs from outside the repository (D-4d, R-68).
Standard library only; the Pages workflow runs it before build.py.

    python -I playground/fetch_runtime.py [--tests] --dest DIR

Into DIR, which must be outside the repository (build.py's clean-tree check counts
untracked files):
- the Pyodide 314.0.0 core archive, from the GitHub release, checked against
  `runtime.CORE_SHA256`;
- the Pyodide-built wheels `runtime.ROOTS` needs, closed over the lock's `depends`,
  from Pyodide's CDN, each checked against its sha256 in that checked archive's lock;
- `rfc8785` and `jsonschema`, found through PyPI's JSON API and checked against the
  hashes `requirements-acs.txt` pins;
- with `--tests` (D-5a, R-72), `runtime.TEST_ROOTS` too: the closure grows by the wheels
  pytest needs, checked the same way, for `tools/pyodide/`. `build.py` picks only the
  site's wheels from the folder, so the site is the same either way.
Each download is checked before it is written, so a file that doesn't match is never
written, and the fetch stops before build.py can run. A file already in DIR with a
matching hash isn't downloaded again. These hosts are used here only, at build time:
the site's visitors fetch from the site alone. Adapted from the D-3a harness's fetch."""

import argparse
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":  # python -I puts neither this folder nor the cwd on sys.path
    sys.path.append(str(ROOT))
from playground import runtime  # noqa: E402

HEADERS = {"User-Agent": "guardian-playground-fetch"}
TIMEOUT_S = 120
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return response.read()


def get(url: str, dest: Path, expected: set) -> str:
    """Put the file at `url` in `dest` unless a matching one is already there."""
    if dest.exists() and runtime.sha256(dest.read_bytes()) in expected:
        return "kept"
    data = download(url)
    digest = runtime.sha256(data)
    if digest not in expected:
        raise runtime.BuildError(f"{url} gave sha256 {digest}, not {sorted(expected)}")
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    part.replace(dest)
    return "fetched"


def pypi_wheel(name: str, version: str, hashes: set) -> tuple:
    """(file name, URL) of the one wheel PyPI lists for name==version with a pinned hash."""
    meta = json.loads(download(PYPI_JSON.format(name=name, version=version)))
    found = [f for f in meta["urls"]
             if f["packagetype"] == "bdist_wheel" and f["digests"]["sha256"] in hashes]
    if len(found) != 1:
        raise runtime.BuildError(f"PyPI lists {len(found)} pinned wheels for {name}=={version}")
    file_name = found[0]["filename"]
    if Path(file_name).name != file_name or not file_name.startswith(f"{name}-{version}-"):
        raise runtime.BuildError(f"PyPI's file name {file_name!r} isn't a {name} {version} wheel")
    return file_name, found[0]["url"]


def fetch(dest: Path, reqs: str, tests: bool = False) -> dict:
    """{file name: "fetched" or "kept"} for everything build.py needs, and with `tests`
    for what the Pyodide test run needs too."""
    if dest.resolve().is_relative_to(ROOT):
        raise runtime.BuildError(f"{dest} is inside the repository; use a folder outside it")
    dest.mkdir(parents=True, exist_ok=True)
    core = dest / runtime.CORE_NAME
    done = {core.name: get(runtime.CORE_URL, core, {runtime.CORE_SHA256})}
    lock = runtime.core_lock(core.read_bytes())
    roots = runtime.ROOTS + (runtime.TEST_ROOTS if tests else ())
    for name in runtime.closure(lock, roots):
        file_name = lock[name]["file_name"]
        done[file_name] = get(runtime.CDN + file_name, dest / file_name, {lock[name]["sha256"]})
    for name, version in runtime.PYPI:
        hashes = runtime.pinned_hashes(reqs, name, version)
        if not hashes:
            raise runtime.BuildError(f"requirements-acs.txt pins no hash for {name}=={version}")
        kept = [w.name for w in sorted(dest.glob(f"{name}-{version}-*.whl"))
                if runtime.sha256(w.read_bytes()) in hashes]
        if kept:
            done[kept[0]] = "kept"
            continue
        file_name, url = pypi_wheel(name, version, hashes)
        done[file_name] = get(url, dest / file_name, hashes)
    return done


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the playground's Pyodide runtime.")
    parser.add_argument("--dest", type=Path, required=True,
                        help="the download folder, outside the repository")
    parser.add_argument("--tests", action="store_true",
                        help="also fetch what the test suite needs under Pyodide")
    args = parser.parse_args(argv)
    try:
        reqs = (ROOT / "requirements-acs.txt").read_text(encoding="utf-8")
        done = fetch(args.dest, reqs, tests=args.tests)
    except runtime.BuildError as exc:
        print(f"FETCH STOPPED: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:  # URLError is an OSError
        print(f"FETCH STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(done, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
