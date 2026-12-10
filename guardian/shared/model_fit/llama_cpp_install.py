# component: shared_mimo_hub
# role: llama_cpp_build_install
# consumes: guardian/shared/model_fit/llama_cpp_build.py,
#           guardian/shared/model_fit/runtime_adapter.py,
#           GitHub releases (ggml-org/llama.cpp)
# produces: InstallFailed, install_dir, installed_binary, install_build, default_root,
#           sha256_of
# db_role: none

"""Downloads and unpacks the pinned llama.cpp build
(HERA-024-SUB-5-BUG-1-SUB-2, the download; D13).

    .venv\\Scripts\\python -m guardian.shared.model_fit.llama_cpp_install [--root DIR]

install_build() puts a build (llama_cpp_build.py) at root/<build>/<flavour>/,
with llama-server and the CUDA runtime in one folder:
1. Each asset is downloaded to root/downloads/, resuming a partial download,
   and checked against its pinned size and SHA-256 before it's unpacked.
2. The assets are unpacked into a staging folder. A Linux tarball's single
   top-level folder is flattened, so both archives land side by side (the
   binary finds its libraries through $ORIGIN; Windows looks in the exe's
   folder). Members that would land outside the folder are refused.
3. `llama-server --version` must report the pinned build.
4. A manifest (BUILD.json) is written, then the folder is renamed into place,
   so an install is either complete or absent. The archives are deleted.

It needs about three times the archives' size free (archives plus contents).
"""

import argparse
import hashlib
import json
import os
import platform
import posixpath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

from guardian.shared.model_fit.llama_cpp_build import (
    BuildUnavailable,
    LlamaCppBuild,
    build_by_flavour,
    build_for_this_machine,
)

MANIFEST = "BUILD.json"
CHUNK = 1 << 20
SPACE_FACTOR = 3  # the archives, plus their unpacked contents (about 1.3-2x)


class InstallFailed(RuntimeError):
    """The build couldn't be downloaded, verified or unpacked; nothing was installed."""


def default_root() -> Path:
    """Per user: %LOCALAPPDATA%\\hera\\llama.cpp, or $XDG_DATA_HOME/hera/llama.cpp."""
    if platform.system() == "Windows" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "hera" / "llama.cpp"
    data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(data) / "hera" / "llama.cpp"


def install_dir(root: Path, build: LlamaCppBuild) -> Path:
    return Path(root) / build.build / build.flavour


def installed_binary(root: Path, build: LlamaCppBuild) -> Optional[Path]:
    """llama-server's path if this build is fully installed under root, else None."""
    folder = install_dir(root, build)
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    binary = folder / build.binary_name
    expected = {a.name: a.sha256 for a in build.assets}
    if manifest.get("build") != build.build or manifest.get("assets") != expected:
        return None
    return binary if binary.is_file() else None


def flavour_of(binary) -> Optional[str]:
    """The CUDA flavour of an installed build's binary, from the manifest
    beside it (e.g. "win-cuda-13.4-x64"), or None for a binary installed by
    hand. The fit key records it (A6)."""
    try:
        manifest = json.loads((Path(binary).parent / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    flavour = manifest.get("flavour") if isinstance(manifest, dict) else None
    return flavour if isinstance(flavour, str) and flavour else None


def _open_url(url: str, offset: int):
    headers = {"User-Agent": "hera-llama-cpp-install"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def sha256_of(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest


def download(url: str, target: Path, size: int, sha256: str, open_url=_open_url) -> Path:
    """target, downloaded and verified. A complete verified file is reused; a
    partial one (target.part) is resumed when the server honours the range."""
    if target.is_file() and target.stat().st_size == size:
        if sha256_of(target).hexdigest() == sha256:
            return target
        target.unlink()
    part = target.with_name(target.name + ".part")
    offset = part.stat().st_size if part.is_file() else 0
    if offset > size:
        part.unlink()
        offset = 0
    digest = sha256_of(part) if offset else hashlib.sha256()
    if offset < size:  # a complete .part (interrupted before its rename) is only verified
        try:
            with open_url(url, offset) as response:
                if offset and response.status != 206:  # the range was ignored: start again
                    offset, digest = 0, hashlib.sha256()
                with part.open("ab" if offset else "wb") as out:
                    for chunk in iter(lambda: response.read(CHUNK), b""):
                        out.write(chunk)
                        digest.update(chunk)
        except OSError as exc:  # URLError and HTTPError included; the .part is kept
            raise InstallFailed(f"downloading {url} failed: {exc}") from exc
    got = part.stat().st_size
    if got != size or digest.hexdigest() != sha256:
        part.unlink()
        raise InstallFailed(
            f"{target.name}: got {got} bytes with SHA-256 {digest.hexdigest()}, "
            f"expected {size} bytes with {sha256}"
        )
    os.replace(part, target)
    return target


def _inside(name: str) -> bool:
    """A relative archive path that stays inside the folder it's unpacked into."""
    if ":" in name or name.startswith(("/", "\\")):
        return False
    path = posixpath.normpath(name.replace("\\", "/"))
    return path != ".." and not path.startswith("../")


def _tar_member_ok(m: tarfile.TarInfo) -> bool:
    if m.isdev() or not _inside(m.name):
        return False
    if m.issym():  # relative to the link's own folder
        return _inside(posixpath.join(posixpath.dirname(m.name), m.linkname))
    return not m.islnk() or _inside(m.linkname)  # a hard link names an archive path


def unpack(archive: Path, dest: Path) -> None:
    """Unpacks a .zip or .tar.gz into dest, refusing members outside it."""
    dest.mkdir(parents=True)
    try:
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                bad = [n for n in z.namelist() if not _inside(n)]
                if bad:
                    raise InstallFailed(f"{archive.name}: unsafe member {bad[0]!r}")
                z.extractall(dest)
        else:
            with tarfile.open(archive, "r:gz") as t:
                members = t.getmembers()
                bad = [m.name for m in members if not _tar_member_ok(m)]
                if bad:
                    raise InstallFailed(f"{archive.name}: unsafe member {bad[0]!r}")
                if hasattr(tarfile, "data_filter"):
                    t.extractall(dest, members, filter="data")
                else:  # Python without extraction filters; members were checked above
                    t.extractall(dest, members)
    except (zipfile.BadZipFile, tarfile.TarError, EOFError) as exc:
        raise InstallFailed(f"{archive.name} isn't a readable archive: {exc}") from exc


def _merge_flat(src: Path, dest: Path) -> None:
    """Moves src's contents into dest; a single top-level folder is flattened."""
    entries = list(src.iterdir())
    if len(entries) == 1 and entries[0].is_dir() and not entries[0].is_symlink():
        src = entries[0]
    dest.mkdir(exist_ok=True)
    for entry in src.iterdir():
        target = dest / entry.name
        if target.exists() or target.is_symlink():
            raise InstallFailed(f"two assets both contain {entry.name}")
        os.replace(entry, target)


def _version_of(binary: Path) -> str:
    from guardian.shared.model_fit.runtime_adapter import LlamaServerAdapter

    return LlamaServerAdapter(binary, binary.parent).version()


def install_build(
    build: LlamaCppBuild,
    root: Path,
    open_url=_open_url,
    version_of: Callable[[Path], str] = _version_of,
    disk_free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
    log: Callable[[str], None] = lambda message: None,
) -> Path:
    """Installs build under root (see the module docstring) and returns
    llama-server's path. An existing complete install is reused."""
    root = Path(root).resolve()
    existing = installed_binary(root, build)
    if existing:
        return existing
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    needed = SPACE_FACTOR * sum(a.size for a in build.assets)
    if disk_free(root) < needed:
        raise InstallFailed(f"{root} needs {needed / 1e9:.1f} GB free for {build.flavour}")
    archives = []
    for asset in build.assets:
        log(f"{asset.name} ({asset.size / 1e6:.0f} MB)")
        archives.append(
            download(build.url(asset), downloads / asset.name, asset.size, asset.sha256, open_url)
        )
    final = install_dir(root, build)
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{build.flavour}-", dir=final.parent))
    try:
        folder = staging / build.flavour
        for i, archive in enumerate(archives):
            unpack(archive, staging / f"asset{i}")
            _merge_flat(staging / f"asset{i}", folder)
        binary = folder / build.binary_name
        if not binary.is_file():
            raise InstallFailed(f"{build.flavour}: no {build.binary_name} in the archives")
        try:
            version = version_of(binary)
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            raise InstallFailed(f"{binary.name} --version failed: {exc}") from exc
        if version != build.build:
            raise InstallFailed(f"{binary.name} reports {version}, not {build.build}")
        manifest = {
            "build": build.build,
            "flavour": build.flavour,
            "assets": {a.name: a.sha256 for a in build.assets},
        }
        (folder / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if final.exists():  # an incomplete or stale install
            shutil.rmtree(final)
        os.replace(folder, final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    for archive in archives:
        archive.unlink(missing_ok=True)
    return final / build.binary_name


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m guardian.shared.model_fit.llama_cpp_install")
    parser.add_argument("--root", type=Path, default=None, help="install folder")
    parser.add_argument("--flavour", help="skip detection, e.g. ubuntu-cuda-12.8-x64")
    parser.add_argument("--dry-run", action="store_true", help="print the choice only")
    args = parser.parse_args(argv)
    root = args.root or default_root()
    try:
        build = build_by_flavour(args.flavour) if args.flavour else build_for_this_machine()
    except BuildUnavailable as exc:
        print(f"No build: {exc}", file=sys.stderr)
        return 2
    print(f"llama.cpp {build.build} {build.flavour} -> {install_dir(root, build)}")
    if args.dry_run:
        return 0
    try:
        binary = install_build(build, root, log=lambda m: print(f"  {m}", flush=True))
    except InstallFailed as exc:
        print(f"Install failed: {exc}", file=sys.stderr)
        return 1
    print(binary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
