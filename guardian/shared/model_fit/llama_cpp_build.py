# component: shared_mimo_hub
# role: llama_cpp_build_choice
# consumes: nvidia-ml-py (pynvml, lazily), guardian/shared/model_fit/gpu_probe.py
# produces: PINNED_LLAMA_CPP_BUILD, PINNED_LLAMA_CPP_COMMIT, PINNED_LLAMA_CPP_FULL_COMMIT,
#           ReleaseAsset, LlamaCppBuild, BUILDS, BuildUnavailable, choose_build,
#           cuda_driver_version, cuda_driver_major, build_for_this_machine
# db_role: none

"""Which llama.cpp release build runs on this machine
(HERA-024-SUB-5-BUG-1-SUB-2, the build choice; D6 and D13).

HERA pins one llama.cpp release, the build its reservations were measured
with, and uses llama.cpp's own prebuilt binaries for it. v1 is NVIDIA on
Windows and Linux (D1), so the choice is the CUDA build for the OS and CPU
architecture that the NVIDIA driver can run:
- The driver's CUDA version comes from NVML
  (nvmlSystemGetCudaDriverVersion_v2, e.g. 13040 for 13.4).
- A driver runs a runtime of its own major version or older, so a 13.x or
  newer driver gets the CUDA 13.4 build, and a 12.x driver the CUDA 12 build
  (12.4 on Windows, 12.8 on Linux). Older drivers get BuildUnavailable.
- Each CUDA build is two release assets: llama.cpp itself, and the CUDA
  runtime it needs (cudart, cuBLAS), which go in the same folder.

Every asset's size and SHA-256 are pinned here, from the GitHub release's
asset digests, so a download is verified before it's unpacked
(llama_cpp_install.py). Changing the pin means re-measuring the reservation
table and replacing BUILDS.

Not covered yet: arm64 CUDA builds, and the Vulkan, ROCm and Metal builds a
later AMD or Apple probe would need (the b11228 release has them). A build
without kernels for a GPU's architecture fails loudly when a model loads.
"""

import platform
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from guardian.shared.model_fit.gpu_probe import _load_nvml

PINNED_LLAMA_CPP_BUILD = "b11228"  # the SUB-4 spike's build
# Its source revision, as llama-server reports it in --version and in
# system_fingerprint ("b11228-4364bf723"); P4-S6 compares evidence against it.
PINNED_LLAMA_CPP_COMMIT = "4364bf723"
# The full upstream commit of the b11228 tag, as GitHub's refs/tags/b11228
# names it (a lightweight tag; resolved 2026-10-09, P4-S6 review round two).
PINNED_LLAMA_CPP_FULL_COMMIT = "4364bf7232e65c34eca8d9500c5464389662de6b"
RELEASES_URL = "https://github.com/ggml-org/llama.cpp/releases/download"


class BuildUnavailable(RuntimeError):
    """No pinned llama.cpp build runs on this machine; the reason says why."""


@dataclass(frozen=True)
class ReleaseAsset:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class LlamaCppBuild:
    build: str  # the release tag, e.g. "b11228"
    flavour: str  # e.g. "win-cuda-13.4-x64"
    system: str  # platform.system(): "Windows" or "Linux"
    arch: str  # "x64"
    cuda_major: int
    assets: Tuple[ReleaseAsset, ...]

    @property
    def binary_name(self) -> str:
        return "llama-server.exe" if self.system == "Windows" else "llama-server"

    def url(self, asset: ReleaseAsset) -> str:
        return f"{RELEASES_URL}/{self.build}/{asset.name}"


def _cuda(system, flavour, cuda_major, main, cudart) -> LlamaCppBuild:
    return LlamaCppBuild(
        PINNED_LLAMA_CPP_BUILD,
        flavour,
        system,
        "x64",
        cuda_major,
        (ReleaseAsset(*main), ReleaseAsset(*cudart)),
    )


# b11228's assets (GitHub release digests, read 2026-09-30). Newest CUDA first.
BUILDS: Tuple[LlamaCppBuild, ...] = (
    _cuda(
        "Windows",
        "win-cuda-13.4-x64",
        13,
        (
            "llama-b11228-bin-win-cuda-13.4-x64.zip",
            153_536_113,
            "39e31558a8c3fa7ebb7d4d7612cee83e9a07358bb96f8b9149fa451e368471ef",
        ),
        (
            "cudart-llama-bin-win-cuda-13.4-x64.zip",
            423_535_356,
            "738f8c251ac22b70c3ae6f83a10cf222725df0395246a2cf58f32bdb85fbe668",
        ),
    ),
    _cuda(
        "Windows",
        "win-cuda-12.4-x64",
        12,
        (
            "llama-b11228-bin-win-cuda-12.4-x64.zip",
            264_518_978,
            "c2e123b8157b56f9cd68a0f46cdf33013170dc9252c09b7e47798fe9f39b266a",
        ),
        (
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            391_443_627,
            "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        ),
    ),
    _cuda(
        "Linux",
        "ubuntu-cuda-13.4-x64",
        13,
        (
            "llama-b11228-bin-ubuntu-cuda-13.4-x64.tar.gz",
            152_889_568,
            "c8339c54bd466b35ae4678d07154975ee4d005c73819996cea0db28e8e1b318e",
        ),
        (
            "cudart-llama-b11228-bin-ubuntu-cuda-13.4-x64.tar.gz",
            440_236_556,
            "4d4d6a3ff5944f73c2b759779b240e6283b37b1a136e7d7c827c2a0014c360a2",
        ),
    ),
    _cuda(
        "Linux",
        "ubuntu-cuda-12.8-x64",
        12,
        (
            "llama-b11228-bin-ubuntu-cuda-12.8-x64.tar.gz",
            172_256_486,
            "c10e4c58b2ff953e69564fb5e37fddc5a105ec00e8e278e1ebeab3de374e6787",
        ),
        (
            "cudart-llama-b11228-bin-ubuntu-cuda-12.8-x64.tar.gz",
            594_377_729,
            "4643a7cc9f95c8b4c774c645eae13ddad39afde9a21b0d6168636e7ee51dd278",
        ),
    ),
)

_ARCHES = {"amd64": "x64", "x86_64": "x64", "x64": "x64", "arm64": "arm64", "aarch64": "arm64"}


def build_by_flavour(flavour: str) -> LlamaCppBuild:
    for build in BUILDS:
        if build.flavour == flavour:
            return build
    known = ", ".join(b.flavour for b in BUILDS)
    raise BuildUnavailable(f"no pinned build {flavour!r} (known: {known})")


def choose_build(system: str, machine: str, cuda_version: Optional[int]) -> LlamaCppBuild:
    """The pinned build for an OS (platform.system()), a CPU architecture
    (platform.machine()) and the NVIDIA driver's CUDA version (NVML's integer,
    e.g. 13040; None when there's no NVIDIA driver). BuildUnavailable otherwise."""
    arch = _ARCHES.get(machine.lower(), machine)
    candidates = [b for b in BUILDS if b.system == system and b.arch == arch]
    if not candidates:
        raise BuildUnavailable(
            f"no pinned llama.cpp build for {system} on {machine} yet "
            "(v1: NVIDIA CUDA on Windows and Linux, x64)"
        )
    if cuda_version is None:
        raise BuildUnavailable("no NVIDIA driver, so no CUDA build can run (v1 is NVIDIA only)")
    major = cuda_version // 1000
    for build in candidates:  # newest CUDA first
        if build.cuda_major <= major:
            return build
    oldest = min(b.cuda_major for b in candidates)
    raise BuildUnavailable(
        f"the NVIDIA driver supports CUDA {major}.{cuda_version % 1000 // 10}; the pinned "
        f"builds need CUDA {oldest}.x or newer (update the driver)"
    )


def cuda_driver_version(nvml_loader: Callable[[], object] = _load_nvml) -> Optional[int]:
    """The CUDA version the NVIDIA driver supports (e.g. 13040), or None when
    there's no nvidia-ml-py or no NVIDIA driver."""
    try:
        nvml = nvml_loader()
    except ImportError:
        return None
    try:
        nvml.nvmlInit()
    except nvml.NVMLError:
        return None
    try:
        return int(nvml.nvmlSystemGetCudaDriverVersion_v2())
    except nvml.NVMLError:
        return None
    finally:
        nvml.nvmlShutdown()


def cuda_driver_major(nvml_loader: Callable[[], object] = _load_nvml) -> Optional[int]:
    """The CUDA major version the driver supports (13 from 13040), or None
    when unknown. The fit key's part (A6): the model host and the fit-check
    CLI must derive it the same way, so both call this."""
    version = cuda_driver_version(nvml_loader)
    return version // 1000 if version else None


def build_for_this_machine(nvml_loader: Callable[[], object] = _load_nvml) -> LlamaCppBuild:
    return choose_build(platform.system(), platform.machine(), cuda_driver_version(nvml_loader))
