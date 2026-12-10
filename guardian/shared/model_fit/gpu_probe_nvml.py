# component: shared_mimo_hub
# role: nvidia_gpu_probe
# consumes: nvidia-ml-py (pynvml, lazily), guardian/shared/model_fit/gpu_probe.py,
#           guardian/shared/model_fit/windows_gpu_counters.py
# produces: NvmlProbe, WindowsCountersProbe, is_wsl
# db_role: none

"""The NVIDIA probes (HERA-024-SUB-5-BUG-1-SUB-1, D1): NVML on Windows and
Linux, plus the performance counters for per-process memory on Windows.

NvmlProbe reads devices and memory through NVML on both systems. Per process:
- Linux: NVML's running-process lists (compute and graphics). A process
  NVML can't size (usedGpuMemory N/A, as in some containers) raises
  PerProcessUnsupported instead of reading 0.
- WSL2: the Windows driver underneath doesn't expose per-process memory, so
  the probe reads the whole card only.
- Windows: N/A under the display driver model, so WindowsCountersProbe
  takes the per-process figures from the counters and the rest from NVML.

drives_display (the budget's desktop margin): under the Windows display
driver model (WDDM) every GPU counts as display-attached, because Windows
can composite onto it with no monitor wired to it (SP-1: dwm.exe holds
memory on the laptop's GPU). Elsewhere NVML's display_active or display_mode
decides; if neither can be read, the probe assumes a display, which keeps
the larger margin.

A PID inside a container with its own PID namespace isn't the PID NVML
reports, so it reads 0. The measurement (SUB-4) cross-checks the
per-process sum against the whole-card delta before trusting it.
"""

import platform
from typing import Dict, Iterable, List, Optional

from guardian.shared.model_fit.gpu_probe import (
    MB,
    PER_PROCESS,
    WHOLE_CARD,
    GpuDevice,
    GpuMemory,
    GpuProbe,
    GpuProbeUnavailable,
    PerProcessUnsupported,
    ProcessMemory,
)

NVML_DRIVER_WDDM = 0


def is_wsl() -> bool:
    return "microsoft" in platform.uname().release.lower()


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class NvmlProbe(GpuProbe):
    backend = "nvml"

    def __init__(self, nvml, system: str, wsl: Optional[bool] = None):
        self._nvml = nvml
        self._system = system
        wsl = is_wsl() if wsl is None else wsl
        self.attribution = PER_PROCESS if system == "Linux" and not wsl else WHOLE_CARD
        try:
            nvml.nvmlInit()
        except nvml.NVMLError as exc:
            raise GpuProbeUnavailable(f"NVML didn't start (no NVIDIA driver?): {exc}") from exc
        self._open = True
        try:
            self._devices = self._read_devices()
        except GpuProbeUnavailable:
            self.close()
            raise
        if not self._devices:
            self.close()
            raise GpuProbeUnavailable("NVML sees no NVIDIA GPU")

    def _call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except self._nvml.NVMLError as exc:
            raise GpuProbeUnavailable(f"NVML {fn.__name__} failed: {exc}") from exc

    def _handle(self, index: int):
        if not any(d.index == index for d in self._devices):
            raise ValueError(f"no GPU with index {index} on the nvml probe")
        return self._call(self._nvml.nvmlDeviceGetHandleByIndex, index)

    def _read_devices(self) -> List[GpuDevice]:
        nvml = self._nvml
        driver = _text(self._call(nvml.nvmlSystemGetDriverVersion))
        devices = []
        for index in range(self._call(nvml.nvmlDeviceGetCount)):
            handle = self._call(nvml.nvmlDeviceGetHandleByIndex, index)
            total = self._call(nvml.nvmlDeviceGetMemoryInfo, handle).total / MB
            devices.append(
                GpuDevice(
                    index=index,
                    name=_text(self._call(nvml.nvmlDeviceGetName, handle)),
                    uuid=_text(self._call(nvml.nvmlDeviceGetUUID, handle)),
                    driver_version=driver,
                    total_mb=total,
                    drives_display=self._drives_display(handle),
                    backend=self.backend,
                )
            )
        return devices

    def _drives_display(self, handle) -> bool:
        nvml = self._nvml
        if self._system == "Windows":
            try:
                model = nvml.nvmlDeviceGetDriverModel(handle)
                current = model[0] if isinstance(model, (list, tuple)) else model
                if current == NVML_DRIVER_WDDM:
                    return True
            except nvml.NVMLError:
                return True
        readings = []
        for query in ("nvmlDeviceGetDisplayActive", "nvmlDeviceGetDisplayMode"):
            try:
                readings.append(bool(getattr(nvml, query)(handle)))
            except nvml.NVMLError:
                continue
        return any(readings) if readings else True

    def devices(self) -> List[GpuDevice]:
        return list(self._devices)

    def memory(self, index: int) -> GpuMemory:
        nvml, handle = self._nvml, self._handle(index)
        version = getattr(nvml, "nvmlMemory_v2", None)
        if version is not None:
            try:
                m = nvml.nvmlDeviceGetMemoryInfo(handle, version=version)
                return GpuMemory(m.total / MB, m.free / MB, m.used / MB, m.reserved / MB)
            except (nvml.NVMLError, TypeError):
                pass  # an older driver or binding: fall back to v1, without reserved
        m = self._call(nvml.nvmlDeviceGetMemoryInfo, handle)
        return GpuMemory(m.total / MB, m.free / MB, m.used / MB, None)

    def process_memory(self, index: int, pids: Iterable[int]) -> Dict[int, ProcessMemory]:
        pids = list(pids)
        if self.attribution != PER_PROCESS:
            return super().process_memory(index, pids)
        nvml, handle = self._nvml, self._handle(index)
        listed, sized = set(), {}  # a process can be in both lists, with the same figure
        for query in (
            nvml.nvmlDeviceGetComputeRunningProcesses,
            nvml.nvmlDeviceGetGraphicsRunningProcesses,
        ):
            for proc in self._call(query, handle):
                listed.add(proc.pid)
                if proc.usedGpuMemory is not None:
                    sized[proc.pid] = max(sized.get(proc.pid, 0), proc.usedGpuMemory)
        out = {}
        for pid in pids:
            if pid in listed and pid not in sized:
                raise PerProcessUnsupported(f"NVML can't size process {pid}'s GPU memory")
            out[pid] = ProcessMemory(pid, sized.get(pid, 0) / MB, None)
        return out

    def close(self) -> None:
        if getattr(self, "_open", False):
            self._open = False
            try:
                self._nvml.nvmlShutdown()
            except self._nvml.NVMLError:
                pass


class WindowsCountersProbe(GpuProbe):
    """NVML for the device and its memory; the performance counters for what
    each process holds. With one NVIDIA GPU, a process's figures are taken on
    the adapter where it holds the most dedicated memory (an integrated GPU
    holds little); select_probe() doesn't use this probe with several."""

    backend = "nvml+windows_counters"
    attribution = PER_PROCESS

    def __init__(self, nvml_probe: NvmlProbe, counters):
        self._nvml_probe = nvml_probe
        self._counters = counters

    def devices(self) -> List[GpuDevice]:
        return self._nvml_probe.devices()

    def memory(self, index: int) -> GpuMemory:
        return self._nvml_probe.memory(index)

    def process_memory(self, index: int, pids: Iterable[int]) -> Dict[int, ProcessMemory]:
        self._nvml_probe._handle(index)  # validates the index
        try:
            reading = self._counters.read()
        except OSError as exc:
            raise GpuProbeUnavailable(f"GPU performance counters failed: {exc}") from exc
        out = {}
        for pid in pids:
            adapters = {luid: v for (p, luid), v in reading.items() if p == pid}
            if not adapters:
                out[pid] = ProcessMemory(pid, 0.0, 0.0)
                continue
            dedicated, shared = max(adapters.values(), key=lambda v: v[0])
            out[pid] = ProcessMemory(pid, dedicated / MB, shared / MB)
        return out

    def close(self) -> None:
        self._counters.close()
        self._nvml_probe.close()
