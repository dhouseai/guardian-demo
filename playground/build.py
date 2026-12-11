# component: playground
# role: playground_site_build
# consumes: the repository's committed files (git), a Pyodide core archive, a wheel folder
# produces: the static site folder (index.html, code.zip, pyodide/, wheels/,
#           THIRD_PARTY_NOTICES.txt, manifest.json)
# db_role: none

"""Build the playground's static site (D-4b). Standard library only.

    python -I playground/build.py --core ARCHIVE_OR_DIR --wheels DIR [--wheels DIR] --out DIR

Every byte the site serves comes from a checked source, and the build stops at
the first mismatch (the pins are in `runtime.py`, shared with `fetch_runtime.py`,
which downloads the inputs):
- the Pyodide 314.0.0 core files, extracted from the core archive after
  checking it against the release's SHA-256 (`CORE_SHA256`);
- the Pyodide-built wheels the Guardian needs, closed over the lock's
  `depends` from `ROOTS`, each checked against its sha256 in that lock (Pyodide
  checks the same hash again in the browser);
- `rfc8785` and `jsonschema` as the wheels `requirements-acs.txt` pins, by hash;
- `code.zip`: the files under `CODE_PATHS` as committed at HEAD (git's own
  bytes, so the checkout's line endings don't matter), the vendored files
  checked against their `MANIFEST.sha256`; fixed timestamps, so the same commit
  gives the same bytes on any machine. The tree must be clean, so HEAD is what
  is on disk;
- `THIRD_PARTY_NOTICES.txt`: the licences of what the site redistributes
  (`notices.py`), from committed texts checked by hash and from each wheel.
The page re-checks `code.zip`, the two PyPI wheels and the Pyodide lock against
SHA-256s written into `index.html`. `manifest.json` lists every served file with
its size and SHA-256. Nothing is downloaded: the inputs are paths.

The site is built beside `--out` and renamed into place once every check has
passed, so a failed build leaves the last site as it was. An existing `--out` is
replaced only if it is a site this build wrote (its manifest.json lists exactly
the files in it) and holds neither the repository nor an input. The output and
inputs must be outside the repository: the clean-tree check counts untracked files."""

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":  # python -I puts neither this folder nor the cwd on sys.path
    sys.path.append(str(ROOT))
from playground import notices  # noqa: E402
from playground.runtime import (  # noqa: E402
    CORE_NAME,
    CORE_SHA256,
    PYPI,
    ROOTS,
    BuildError,
    closure,
    pinned_hashes,
    sha256,
)

CORE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip",
              "pyodide-lock.json")
CODE_PATHS = ("guardian", "specification", "examples", "playground/__init__.py",
              "playground/scenes.py", "playground/tamper.py", "playground/scorecard.py",
              "playground/scorecard_scenarios.py")
PAGE_INPUTS = ("playground/index.html", "requirements-acs.txt")
ZIP_TIME = (2026, 1, 1, 0, 0, 0)
STOPS = (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile)


def git(root: Path, *args: str, stdin: bytes = b"") -> bytes:
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True,
                              capture_output=True, input=stdin).stdout
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode("utf-8", "replace").strip()
        raise BuildError(f"git {args[0]} failed: {message}") from None


def check_clean(root: Path) -> None:
    if git(root, "status", "--porcelain").strip():
        raise BuildError("the tree isn't clean (untracked files count)")


def check_outside(root: Path, *paths: Path) -> None:
    for path in paths:
        if path.resolve().is_relative_to(root.resolve()):
            raise BuildError(f"{path} is inside the repository; use a folder outside it")


def check_replaceable(out: Path, *keep: Path) -> None:
    """`out` may be replaced only if it holds none of `keep` and is empty, missing,
    or a site this build wrote: its manifest.json lists exactly the files in it."""
    out = out.resolve()
    for path in keep:
        if path.resolve().is_relative_to(out):
            raise BuildError(f"{out} holds {path}; use another folder")
    if not out.exists() or (out.is_dir() and not any(out.iterdir())):
        return
    try:
        listing = json.loads((out / "manifest.json").read_text("utf-8"))["listing"]
        found = {p.relative_to(out).as_posix() for p in out.rglob("*") if not p.is_dir()}
        ours = type(listing) is dict and found == set(listing) | {"manifest.json"}
    except (OSError, ValueError, KeyError, TypeError):
        ours = False
    if not ours:
        raise BuildError(f"{out} isn't a site this build wrote; not replacing it")


def check_core(archive: Path) -> bytes:
    data = archive.read_bytes()
    if sha256(data) != CORE_SHA256:
        raise BuildError(f"{archive.name} doesn't match the Pyodide 314.0.0 core archive")
    return data


def find_wheel(folders, prefix: str) -> Path:
    found = [w for folder in folders for w in folder.iterdir()
             if w.name.lower().startswith(prefix.lower()) and w.name.endswith(".whl")]
    if len(found) != 1:
        raise BuildError(f"{len(found)} wheels match {prefix}* in the wheel folders")
    return found[0]


def lock_wheel(folders, entry: dict) -> bytes:
    data = find_wheel(folders, entry["file_name"]).read_bytes()
    if sha256(data) != entry["sha256"]:
        raise BuildError(f"{entry['file_name']} doesn't match the Pyodide lock")
    return data


def pypi_wheel(folders, reqs: str, name: str, version: str) -> tuple:
    wheel = find_wheel(folders, f"{name}-{version}-")
    data = wheel.read_bytes()
    if sha256(data) not in pinned_hashes(reqs, name, version):
        raise BuildError(f"{wheel.name} isn't a hash requirements-acs.txt pins")
    return wheel.name, data


def committed_files(root: Path, paths) -> dict:
    """{path: bytes} for each regular file under `paths` at HEAD, as git stores it."""
    entries = []
    for record in git(root, "ls-tree", "-r", "-z", "HEAD", "--", *paths).split(b"\0"):
        if record:
            meta, name = record.split(b"\t", 1)
            mode, kind, oid = meta.split()
            if kind == b"blob" and mode in (b"100644", b"100755"):
                entries.append((name.decode("utf-8"), oid))
    batch = git(root, "cat-file", "--batch", stdin=b"".join(oid + b"\n" for _, oid in entries))
    files, at = {}, 0
    for name, _ in entries:
        end = batch.index(b"\n", at)
        size = int(batch[at:end].split()[2])
        files[name] = batch[end + 1:end + 1 + size]
        at = end + 2 + size
    return dict(sorted(files.items()))


def check_manifests(files: dict) -> int:
    """Each committed MANIFEST.sha256: every entry's file, found by stripping the
    entry's upstream prefix, must hash as listed."""
    checked = 0
    for manifest in [f for f in files if f.endswith("MANIFEST.sha256")]:
        base = manifest.rpartition("/")[0]
        for line in files[manifest].decode("utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            parts = name.lstrip("*").split("/")
            target = next((f"{base}/{'/'.join(parts[i:])}" for i in range(len(parts))
                           if f"{base}/{'/'.join(parts[i:])}" in files), None)
            if target is None or sha256(files[target]) != digest:
                raise BuildError(f"{manifest}: {name} is missing or doesn't match")
            checked += 1
    return checked


def code_zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.create_system = 3  # ZipInfo records the host OS (0 on Windows): pin it
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return buf.getvalue()


def write_site(root: Path, core_data: bytes, wheel_dirs: list, site: Path) -> dict:
    listing, served_wheels = {}, {}

    def put(rel: str, data: bytes) -> bytes:
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_bytes(data)
        listing[rel] = {"bytes": len(data), "sha256": sha256(data)}
        return data

    with tarfile.open(fileobj=io.BytesIO(core_data), mode="r:bz2") as tar:
        core = {name: tar.extractfile(f"pyodide/{name}").read() for name in CORE_FILES}
    for name, data in core.items():
        put(f"pyodide/{name}", data)
    lock = json.loads(core["pyodide-lock.json"])["packages"]
    packages = closure(lock, ROOTS)
    for name in packages:
        rel = f"pyodide/{lock[name]['file_name']}"
        served_wheels[rel] = put(rel, lock_wheel(wheel_dirs, lock[name]))

    page = committed_files(root, PAGE_INPUTS)
    reqs = page["requirements-acs.txt"].decode("utf-8")
    page_hashes = {"pyodide/pyodide-lock.json": sha256(core["pyodide-lock.json"])}
    wheels = []
    for name, version in PYPI:
        file_name, data = pypi_wheel(wheel_dirs, reqs, name, version)
        served_wheels[f"wheels/{file_name}"] = put(f"wheels/{file_name}", data)
        wheels.append(file_name)
        page_hashes[f"wheels/{file_name}"] = sha256(data)

    files = committed_files(root, CODE_PATHS)
    entries = check_manifests(files)
    zipped = code_zip(files)
    put("code.zip", zipped)
    page_hashes["code.zip"] = sha256(zipped)
    licence_texts = committed_files(root, (notices.LICENCES,))
    put("THIRD_PARTY_NOTICES.txt", notices.notices(licence_texts, served_wheels))

    html = page["playground/index.html"].decode("utf-8")
    for key, value in (("__PAGE_HASHES__", page_hashes), ("__PYODIDE_PACKAGES__", packages),
                       ("__WHEELS__", wheels)):
        html = html.replace(key, json.dumps(value, indent=1))
    put("index.html", html.encode("utf-8"))

    summary = {"head": git(root, "rev-parse", "HEAD").decode().strip(),
               "code_files": len(files), "spec_manifest_entries_checked": entries,
               "pyodide_packages": packages, "files": len(listing) + 1,
               "bytes": sum(v["bytes"] for v in listing.values())}
    write_manifest(site, {**summary, "listing": listing})
    return summary


def write_manifest(site: Path, manifest: dict) -> None:
    """As bytes, like every other site file: write_text would give CRLF on Windows."""
    (site / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))


def build(root: Path, core: Path, wheel_dirs: list, out: Path) -> dict:
    if core.is_dir():  # fetch_runtime.py's folder: the archive's name comes from runtime.py
        core = core / CORE_NAME
    check_outside(root, core, out, *wheel_dirs)
    check_replaceable(out, root, core, *wheel_dirs)
    check_clean(root)
    core_data = check_core(core)
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}-new-", dir=out.parent))
    old = work.with_name(work.name.replace("-new-", "-old-"))
    try:
        summary = write_site(root, core_data, wheel_dirs, work)
        if out.exists():
            out.rename(old)
        try:
            work.rename(out)
        except OSError:
            if old.exists():
                old.rename(out)
            raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)  # only once the new site is in place
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the playground's static site.")
    parser.add_argument("--core", type=Path, required=True,
                        help=f"{CORE_NAME}, or the folder holding it")
    parser.add_argument("--wheels", type=Path, action="append", required=True,
                        help="a folder holding the wheels (repeatable)")
    parser.add_argument("--out", type=Path, required=True, help="the site folder to write")
    args = parser.parse_args(argv)
    try:
        summary = build(ROOT, args.core, args.wheels, args.out)
    except BuildError as exc:
        print(f"BUILD STOPPED: {exc}", file=sys.stderr)
        return 1
    except STOPS as exc:
        print(f"BUILD STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
