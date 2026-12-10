# component: shared_mimo_hub
# role: gpu_memory_probe_interface
# consumes: guardian/shared/model_fit/budget.py, guardian/shared/model_fit/gpu_probe_nvml.py,
#           guardian/shared/model_fit/windows_gpu_counters.py
# produces: GpuProbe, GpuDevice, GpuMemory, ProcessMemory, FakeProbe, select_probe,
#           usable_budget_for, GpuProbeUnavailable, PerProcessUnsupported
# db_role: none

"""What the GPU holds, read the same way on every platform
(HERA-024-SUB-5-BUG-1-SUB-1; spec component 3, decision D1).

The fit check needs three readings from a GPU:
- the device: name, UUID, driver, total VRAM, and whether it drives a
  display (the budget's desktop margin depends on it);
- the driver's memory figures (total, free, used, reserved), for the
  per-machine budget (budget.py) and the whole-card delta;
- per-process memory for the runtime's PIDs, because HERA's budget counts
  only what HERA allocates, not the whole card.

Backends, chosen by select_probe():
- Linux, NVIDIA: NvmlProbe. NVML reports per-process memory.
- Windows, NVIDIA: WindowsCountersProbe. NVML gives the device and memory,
  but reports per-process memory as N/A under the Windows display driver
  model, so the per-process figures come from the "GPU Process Memory"
  performance counters (read through PDH, no PowerShell). Their Shared Usage
  is the Windows spill signal's input; deciding what counts as a spill is the
  measurement's job (SUB-4), since load staging also shows up there.
- Anything else, or no NVIDIA driver: GpuProbeUnavailable, with the reason.
  The fit check reports "couldn't check", never "fits". AMD and Apple
  Silicon backends plug in here later without changing the interface.

A probe whose attribution is WHOLE_CARD can't attribute memory to processes
(WSL2, several NVIDIA GPUs on Windows, or no performance counters): the
measurement falls back to the whole-card delta against an idle baseline.

Units: MB = 10^6 bytes, as in the reservation table and budget.py.
"""

import abc
import logging
import platform
from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from guardian.shared.model_fit.budget import usable_budget_mb

logger = logging.getLogger(__name__)

MB = 1_000_000
PER_PROCESS = "per_process"
WHOLE_CARD = "whole_card"


class GpuProbeUnavailable(RuntimeError):
    """No supported GPU backend on this machine; the reason says why."""


class PerProcessUnsupported(RuntimeError):
    """This probe can't attribute GPU memory to processes (WHOLE_CARD)."""


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    uuid: str
    driver_version: str
    total_mb: float
    drives_display: bool
    backend: str
    # The CUDA major version the driver supports, set by the model host's
    # MachineView at each reading (A6, F2); None when unknown or not read.
    cuda_driver_major: Optional[int] = None


@dataclass(frozen=True)
class GpuMemory:
    """The driver's own figures. free_mb = total - reserved - used; reserved_mb
    is None where the driver doesn't report it separately."""

    total_mb: float
    free_mb: float
    used_mb: float
    reserved_mb: Optional[float] = None


@dataclass(frozen=True)
class ProcessMemory:
    """One process's memory on one GPU. shared_mb is Windows only: its GPU
    allocations currently backed by system RAM (None elsewhere)."""

    pid: int
    dedicated_mb: float
    shared_mb: Optional[float] = None


class GpuProbe(abc.ABC):
    backend: str = ""
    attribution: str = WHOLE_CARD

    @abc.abstractmethod
    def devices(self) -> List[GpuDevice]:
        """Every GPU this backend sees, by index."""

    @abc.abstractmethod
    def memory(self, index: int) -> GpuMemory:
        """The driver's memory figures for one GPU, now."""

    def process_memory(self, index: int, pids: Iterable[int]) -> Dict[int, ProcessMemory]:
        """Memory each of pids holds on GPU index, now. Every requested PID is
        in the result; one holding nothing reads 0. Raises
        PerProcessUnsupported when attribution is WHOLE_CARD."""
        raise PerProcessUnsupported(f"the {self.backend} probe reads the whole card only")

    @abc.abstractmethod
    def close(self) -> None:
        """Release the backend (NVML, PDH). Safe to call twice."""

    def __enter__(self) -> "GpuProbe":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def usable_budget_for(probe: GpuProbe, index: int = 0) -> int:
    """This GPU's usable budget in MB (the SP-1 rule, budget.py). Read it while
    HERA holds nothing on the GPU: the free figure must be the idle one."""
    device = next((d for d in probe.devices() if d.index == index), None)
    if device is None:
        raise ValueError(f"no GPU with index {index} on the {probe.backend} probe")
    mem = probe.memory(index)
    return usable_budget_mb(mem.total_mb, mem.free_mb, device.drives_display)


class FakeProbe(GpuProbe):
    """A scripted GPU for tests. Change memory and processes between reads with
    set_memory() and set_process(); a WHOLE_CARD fake refuses per-process reads."""

    backend = "fake"

    def __init__(
        self,
        devices: Sequence[GpuDevice] = (),
        memory: Optional[Mapping[int, GpuMemory]] = None,
        processes: Optional[Mapping[int, Mapping[int, ProcessMemory]]] = None,
        attribution: str = PER_PROCESS,
    ):
        if attribution not in (PER_PROCESS, WHOLE_CARD):
            raise ValueError(f"attribution must be {PER_PROCESS!r} or {WHOLE_CARD!r}")
        self.attribution = attribution
        self._devices = [replace(d, backend=self.backend) for d in devices]
        self._memory: Dict[int, GpuMemory] = dict(memory or {})
        self._processes = {i: dict(p) for i, p in (processes or {}).items()}
        self.closed = False

    @classmethod
    def single(
        cls,
        total_mb: float = 12820.9,
        free_mb: float = 12064.0,
        drives_display: bool = True,
        attribution: str = PER_PROCESS,
    ) -> "FakeProbe":
        """One GPU, shaped like the laptop RTX 5070 Ti at idle by default."""
        device = GpuDevice(0, "Fake GPU", "GPU-fake-0", "0.0", total_mb, drives_display, "fake")
        used = total_mb - free_mb
        return cls([device], {0: GpuMemory(total_mb, free_mb, used, 0.0)}, attribution=attribution)

    def set_memory(self, index: int, memory: GpuMemory) -> None:
        self._memory[index] = memory

    def set_process(self, index: int, usage: ProcessMemory) -> None:
        self._processes.setdefault(index, {})[usage.pid] = usage

    def remove_process(self, index: int, pid: int) -> None:
        self._processes.get(index, {}).pop(pid, None)

    def devices(self) -> List[GpuDevice]:
        return list(self._devices)

    def memory(self, index: int) -> GpuMemory:
        if index not in self._memory:
            raise ValueError(f"no GPU with index {index} on the fake probe")
        return self._memory[index]

    def process_memory(self, index: int, pids: Iterable[int]) -> Dict[int, ProcessMemory]:
        if self.attribution != PER_PROCESS:
            return super().process_memory(index, pids)
        held = self._processes.get(index, {})
        return {pid: held.get(pid, ProcessMemory(pid, 0.0, None)) for pid in pids}

    def close(self) -> None:
        self.closed = True


def _load_nvml():
    import pynvml  # nvidia-ml-py; imported lazily so a machine without it still starts

    return pynvml


def select_probe(
    system: Optional[str] = None,
    nvml_loader: Callable[[], object] = _load_nvml,
    counters_factory: Optional[Callable[[], object]] = None,
) -> GpuProbe:
    """The probe for this machine (D1), or GpuProbeUnavailable with the reason.
    system, nvml_loader and counters_factory are injectable for tests."""
    from guardian.shared.model_fit.gpu_probe_nvml import NvmlProbe, WindowsCountersProbe

    system = system or platform.system()
    if system not in ("Windows", "Linux"):
        raise GpuProbeUnavailable(f"no GPU probe for {system} yet (v1: NVIDIA on Windows, Linux)")
    try:
        nvml = nvml_loader()
    except ImportError as exc:
        raise GpuProbeUnavailable("nvidia-ml-py isn't installed") from exc
    probe = NvmlProbe(nvml, system)  # raises GpuProbeUnavailable without a driver or GPU
    if system != "Windows":
        return probe
    if len(probe.devices()) > 1:
        logger.warning("several NVIDIA GPUs on Windows: reading the whole card only")
        return probe
    try:
        if counters_factory is None:
            from guardian.shared.model_fit.windows_gpu_counters import WindowsGpuCounters

            counters_factory = WindowsGpuCounters
        counters = counters_factory()
    except OSError as exc:
        logger.warning("no GPU performance counters (%s): reading the whole card only", exc)
        return probe
    return WindowsCountersProbe(probe, counters)
