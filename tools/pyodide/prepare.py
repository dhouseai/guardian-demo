# component: pyodide_test_harness
# role: pyodide_runtime_unpack
# consumes: the folder `playground/fetch_runtime.py --tests` filled, requirements-acs.txt
# produces: a folder for tools/pyodide/run.mjs: pyodide/, wheels/, packages.json
# db_role: none

"""Unpack the Pyodide runtime that tools/pyodide/run.mjs runs the tests under (D-5a, R-72).
Standard library only; the pins are `playground/runtime.py`'s.

    python -I playground/fetch_runtime.py --tests --dest RUNTIME
    python -I tools/pyodide/prepare.py --runtime RUNTIME --out PREPARED

PREPARED must be outside the repository, and new or empty. Into it:
- `pyodide/`: the core archive's files, once the archive matches `runtime.CORE_SHA256`,
  and the wheels of `ROOTS` and `TEST_ROOTS` closed over the lock's `depends`, each
  checked against its sha256 in that lock (Node can't unpack the archive's `.tar.bz2`);
- `wheels/`: `rfc8785` and `jsonschema`, checked against `requirements-acs.txt`'s hashes;
- `packages.json`: the names run.mjs loads.
Every file is checked before anything is written, so a mismatch leaves PREPARED empty."""

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":  # python -I puts neither this folder nor the cwd on sys.path
    sys.path.append(str(ROOT))
from playground import runtime  # noqa: E402


def checked(runtime_dir: Path, reqs: str) -> tuple:
    """(core bytes, {file name: bytes} for pyodide/, {file name: bytes} for wheels/,
    package names), every file checked against its pin."""
    core = (runtime_dir / runtime.CORE_NAME).read_bytes()
    if runtime.sha256(core) != runtime.CORE_SHA256:
        raise runtime.BuildError(f"{runtime.CORE_NAME} doesn't match the Pyodide core archive")
    lock = runtime.core_lock(core)
    names = runtime.closure(lock, runtime.ROOTS + runtime.TEST_ROOTS)
    lock_wheels = {}
    for name in names:
        entry = lock[name]
        data = (runtime_dir / entry["file_name"]).read_bytes()
        if runtime.sha256(data) != entry["sha256"]:
            raise runtime.BuildError(f"{entry['file_name']} doesn't match the Pyodide lock")
        lock_wheels[entry["file_name"]] = data
    pypi_wheels = {}
    for name, version in runtime.PYPI:
        hashes = runtime.pinned_hashes(reqs, name, version)
        found = {}
        for wheel in sorted(runtime_dir.glob(f"{name}-{version}-*.whl")):
            data = wheel.read_bytes()  # kept: what is written is what was hashed
            if runtime.sha256(data) in hashes:
                found[wheel.name] = data
        if len(found) != 1:
            raise runtime.BuildError(
                f"{len(found)} pinned {name} {version} wheels in {runtime_dir}")
        pypi_wheels.update(found)
    return core, lock_wheels, pypi_wheels, list(runtime.ROOTS + runtime.TEST_ROOTS)


def prepare(runtime_dir: Path, out: Path, reqs: str) -> dict:
    if out.resolve().is_relative_to(ROOT):
        raise runtime.BuildError(f"{out} is inside the repository; use a folder outside it")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise runtime.BuildError(f"{out} isn't a new or empty folder")
    core, lock_wheels, pypi_wheels, packages = checked(runtime_dir, reqs)
    out.mkdir(parents=True, exist_ok=True)
    # From the checked bytes, not the file again: it could have changed since the check.
    with tarfile.open(fileobj=io.BytesIO(core), mode="r:bz2") as tar:
        tar.extractall(out, filter="data")  # the core's files sit under pyodide/
    for file_name, data in lock_wheels.items():
        (out / "pyodide" / file_name).write_bytes(data)
    (out / "wheels").mkdir()
    for file_name, data in pypi_wheels.items():
        (out / "wheels" / file_name).write_bytes(data)
    (out / "packages.json").write_text(json.dumps(packages), encoding="utf-8")
    return {"pyodide": sorted(lock_wheels), "wheels": sorted(pypi_wheels), "packages": packages}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Unpack the Pyodide runtime for run.mjs.")
    parser.add_argument("--runtime", type=Path, required=True,
                        help="the folder fetch_runtime.py --tests filled")
    parser.add_argument("--out", type=Path, required=True,
                        help="a new or empty folder outside the repository")
    args = parser.parse_args(argv)
    try:
        reqs = (ROOT / "requirements-acs.txt").read_text(encoding="utf-8")
        done = prepare(args.runtime, args.out, reqs)
    except runtime.BuildError as exc:
        print(f"PREPARE STOPPED: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        print(f"PREPARE STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(done, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
