# component: m24_test_suite
# role: llama_cpp_build_verification
# consumes: guardian/shared/model_fit/llama_cpp_build.py,
#           guardian/shared/model_fit/llama_cpp_install.py
# produces: pytest_m24_sub5_bug1_sub2_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SUB-2: choosing and installing the pinned llama.cpp
build. NVML and the network are faked, and the archives are built in the
test, so nothing is downloaded and no GPU is needed."""

import hashlib
import io
import json
import os
import platform
import re
import tarfile
import zipfile
from pathlib import Path

import pytest

from guardian.shared.model_fit import llama_cpp_install as inst
from guardian.shared.model_fit.llama_cpp_build import (
    BUILDS,
    PINNED_LLAMA_CPP_BUILD,
    BuildUnavailable,
    LlamaCppBuild,
    ReleaseAsset,
    build_by_flavour,
    choose_build,
    cuda_driver_major,
    cuda_driver_version,
)

# --- choosing ----------------------------------------------------------------


@pytest.mark.parametrize(
    "system, machine, cuda, flavour",
    [
        ("Windows", "AMD64", 13040, "win-cuda-13.4-x64"),  # the laptop (driver 617.14)
        ("Windows", "AMD64", 13000, "win-cuda-13.4-x64"),
        ("Windows", "AMD64", 12080, "win-cuda-12.4-x64"),
        ("Linux", "x86_64", 13040, "ubuntu-cuda-13.4-x64"),
        ("Linux", "x86_64", 12020, "ubuntu-cuda-12.8-x64"),
        ("Linux", "x86_64", 14010, "ubuntu-cuda-13.4-x64"),  # a newer driver runs older CUDA
    ],
)
def test_choose_build(system, machine, cuda, flavour):
    build = choose_build(system, machine, cuda)
    assert build.flavour == flavour and build.system == system
    assert build.build == PINNED_LLAMA_CPP_BUILD


@pytest.mark.parametrize(
    "system, machine, cuda, reason",
    [
        ("Linux", "x86_64", 11080, "CUDA 11.8"),
        ("Windows", "AMD64", None, "no NVIDIA driver"),
        ("Darwin", "arm64", None, "Darwin"),
        ("Linux", "aarch64", 13040, "aarch64"),
    ],
)
def test_choose_build_refuses(system, machine, cuda, reason):
    with pytest.raises(BuildUnavailable, match=reason):
        choose_build(system, machine, cuda)


def test_the_pinned_table():
    assert len({b.flavour for b in BUILDS}) == len(BUILDS)
    for build in BUILDS:
        assert build.build == PINNED_LLAMA_CPP_BUILD and len(build.assets) == 2
        main, cudart = build.assets
        assert main.name.startswith(f"llama-{build.build}-bin-{build.flavour}.")
        assert cudart.name.startswith("cudart-") and build.flavour in cudart.name
        for asset in build.assets:
            assert re.fullmatch(r"[0-9a-f]{64}", asset.sha256) and asset.size > 1_000_000
            assert asset.name.endswith(".zip" if build.system == "Windows" else ".tar.gz")
        assert build.url(main).startswith("https://github.com/ggml-org/llama.cpp/releases/")
    assert build_by_flavour("ubuntu-cuda-12.8-x64").cuda_major == 12
    with pytest.raises(BuildUnavailable, match="known"):
        build_by_flavour("macos-arm64")


class FakeNvml:
    class NVMLError(Exception):
        pass

    def __init__(self, cuda=13040, init_fails=False):
        self.cuda, self.init_fails, self.shut = cuda, init_fails, False

    def nvmlInit(self):
        if self.init_fails:
            raise self.NVMLError("driver not loaded")

    def nvmlSystemGetCudaDriverVersion_v2(self):
        return self.cuda

    def nvmlShutdown(self):
        self.shut = True


def test_cuda_driver_version():
    nvml = FakeNvml()
    assert cuda_driver_version(lambda: nvml) == 13040 and nvml.shut
    assert cuda_driver_version(lambda: FakeNvml(init_fails=True)) is None

    def missing():
        raise ImportError("no pynvml")

    assert cuda_driver_version(missing) is None


def test_cuda_driver_major():
    # The fit key's CUDA part (A6), shared by the model host and the fit-check CLI.
    assert cuda_driver_major(lambda: FakeNvml(cuda=13040)) == 13
    assert cuda_driver_major(lambda: FakeNvml(cuda=12080)) == 12
    assert cuda_driver_major(lambda: FakeNvml(init_fails=True)) is None


# --- installing --------------------------------------------------------------


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def _tar(members: list) -> bytes:
    """members: (name, bytes) for a file, (name, None, target) for a symlink."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data, *link in members:
            info = tarfile.TarInfo(name)
            if link:
                info.type, info.linkname = tarfile.SYMTYPE, link[0]
                t.addfile(info)
            else:
                info.size, info.mode = len(data), 0o755
                t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _build(system: str, archives: dict) -> LlamaCppBuild:
    assets = tuple(
        ReleaseAsset(name, len(data), hashlib.sha256(data).hexdigest())
        for name, data in archives.items()
    )
    return LlamaCppBuild("b11228", "test-flavour", system, "x64", 13, assets)


class FakeServer:
    """Serves archives by URL; honours Range unless ranges=False."""

    def __init__(self, archives: dict, ranges=True, fail_after=None):
        self.archives, self.ranges, self.fail_after = archives, ranges, fail_after
        self.requests = []

    def __call__(self, url, offset):
        name = url.rsplit("/", 1)[1]
        self.requests.append((name, offset))
        data = self.archives[name]
        if self.fail_after is not None:
            data, fail = data[: self.fail_after], True
        else:
            fail = False
        server = self

        class Response(io.BytesIO):
            status = 206 if offset and server.ranges else 200

            def read(self, n=-1):
                chunk = super().read(n)
                if not chunk and fail:
                    raise ConnectionResetError("dropped")
                return chunk

        return Response(data[offset:] if offset and self.ranges else data)


def _install(build, root, server, version="b11228"):
    return inst.install_build(
        build, root, open_url=server, version_of=lambda binary: version, disk_free=lambda p: 1 << 40
    )


WINDOWS = {
    "llama-b11228-bin-test.zip": _zip({"llama-server.exe": b"exe", "ggml-cuda.dll": b"g"}),
    "cudart-llama-bin-test.zip": _zip({"cudart64_13.dll": b"c", "cublas64_13.dll": b"b"}),
}


def test_install_windows_layout_and_reuse(tmp_path):
    build = _build("Windows", WINDOWS)
    server = FakeServer(WINDOWS)
    binary = _install(build, tmp_path, server)
    folder = tmp_path / "b11228" / "test-flavour"
    assert binary == folder / "llama-server.exe"
    assert sorted(p.name for p in folder.iterdir()) == [
        "BUILD.json",
        "cublas64_13.dll",
        "cudart64_13.dll",
        "ggml-cuda.dll",
        "llama-server.exe",
    ]
    manifest = json.loads((folder / "BUILD.json").read_text())
    assert manifest["build"] == "b11228" and set(manifest["assets"]) == set(WINDOWS)
    assert list((tmp_path / "downloads").iterdir()) == []  # archives removed
    assert [p.name for p in (tmp_path / "b11228").iterdir()] == ["test-flavour"]  # no staging
    assert inst.installed_binary(tmp_path, build) == binary
    assert _install(build, tmp_path, FakeServer({})) == binary  # no download the second time


LINUX = {
    "llama-b11228-bin-test.tar.gz": _tar(
        [
            ("llama-b11228/llama-server", b"elf"),
            ("llama-b11228/libllama.so.0", b"so"),
            ("llama-b11228/libllama.so", None, "libllama.so.0"),
        ]
    ),
    "cudart-llama-b11228-bin-test.tar.gz": _tar([("cudart-x/libcudart.so.13", b"rt")]),
}


def test_install_linux_layout_flattens_top_folders(tmp_path):
    build = _build("Linux", LINUX)
    binary = _install(build, tmp_path, FakeServer(LINUX))
    folder = binary.parent
    assert binary.name == "llama-server" and binary.read_bytes() == b"elf"
    assert (folder / "libcudart.so.13").is_file() and (folder / "libllama.so.0").is_file()
    if platform.system() != "Windows":
        assert os.readlink(folder / "libllama.so") == "libllama.so.0"
        assert os.stat(binary).st_mode & 0o100  # still executable


def test_a_bad_hash_or_version_installs_nothing(tmp_path):
    build = _build("Windows", WINDOWS)
    tampered = dict(WINDOWS, **{"cudart-llama-bin-test.zip": _zip({"evil.dll": b"x"})})
    with pytest.raises(inst.InstallFailed, match="SHA-256"):
        _install(build, tmp_path, FakeServer(tampered))
    assert not (tmp_path / "downloads" / "cudart-llama-bin-test.zip.part").exists()
    with pytest.raises(inst.InstallFailed, match="reports b1, not b11228"):
        _install(build, tmp_path, FakeServer(WINDOWS), version="b1")
    assert inst.installed_binary(tmp_path, build) is None
    assert list((tmp_path / "b11228").iterdir()) == []

    def broken(binary):
        raise OSError("missing libcudart")

    with pytest.raises(inst.InstallFailed, match="--version failed"):
        inst.install_build(
            build, tmp_path, FakeServer(WINDOWS), version_of=broken, disk_free=lambda p: 1 << 40
        )


def test_a_dropped_download_resumes(tmp_path):
    build = _build("Windows", WINDOWS)
    name = "llama-b11228-bin-test.zip"
    with pytest.raises(inst.InstallFailed, match="dropped"):
        _install(build, tmp_path, FakeServer(WINDOWS, fail_after=100))
    assert (tmp_path / "downloads" / f"{name}.part").stat().st_size == 100
    server = FakeServer(WINDOWS)
    _install(build, tmp_path, server)
    assert server.requests[0] == (name, 100)


def test_a_server_ignoring_the_range_restarts(tmp_path):
    build = _build("Windows", WINDOWS)
    name = "llama-b11228-bin-test.zip"
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (downloads / f"{name}.part").write_bytes(WINDOWS[name][:50])
    _install(build, tmp_path, FakeServer(WINDOWS, ranges=False))
    assert inst.installed_binary(tmp_path, build) is not None


def test_a_complete_part_is_verified_without_fetching(tmp_path):
    build = _build("Windows", WINDOWS)
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    for name, data in WINDOWS.items():
        (downloads / f"{name}.part").write_bytes(data)
    server = FakeServer(WINDOWS)
    _install(build, tmp_path, server)
    assert server.requests == []


@pytest.mark.parametrize(
    "archives",
    [
        {"a.zip": _zip({"../escape.dll": b"x", "llama-server.exe": b"e"})},
        {"a.tar.gz": _tar([("llama-server", b"e"), ("lib.so", None, "../../etc/passwd")])},
        {"a.tar.gz": _tar([("/abs/llama-server", b"e")])},
    ],
)
def test_unsafe_archives_are_refused(tmp_path, archives):
    system = "Windows" if next(iter(archives)).endswith(".zip") else "Linux"
    with pytest.raises(inst.InstallFailed, match="unsafe member"):
        _install(_build(system, archives), tmp_path, FakeServer(archives))


def test_missing_binary_and_disk_space(tmp_path):
    archives = {"a.zip": _zip({"readme.txt": b"r"})}
    with pytest.raises(inst.InstallFailed, match="no llama-server.exe"):
        _install(_build("Windows", archives), tmp_path, FakeServer(archives))
    with pytest.raises(inst.InstallFailed, match="GB free"):
        inst.install_build(
            _build("Windows", WINDOWS), tmp_path, FakeServer(WINDOWS), disk_free=lambda p: 10
        )


def test_cli_dry_run(tmp_path, capsys):
    assert inst.main(["--root", str(tmp_path), "--flavour", "win-cuda-13.4-x64", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "b11228 win-cuda-13.4-x64" in out and str(Path(tmp_path)) in out
    assert inst.main(["--flavour", "nope", "--dry-run"]) == 2
