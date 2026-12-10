# component: m24_test_suite
# role: gpu_probe_verification
# consumes: guardian/shared/model_fit/gpu_probe.py, guardian/shared/model_fit/gpu_probe_nvml.py,
#           guardian/shared/model_fit/windows_gpu_counters.py
# produces: pytest_m24_sub5_bug1_sub1_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SUB-1: the GPU probes. NVML is faked, so these run on
any OS with no GPU; the last test reads the real card when there is one."""

import platform
from types import SimpleNamespace

import pytest

from guardian.shared.model_fit.gpu_probe import (
    PER_PROCESS,
    WHOLE_CARD,
    FakeProbe,
    GpuMemory,
    GpuProbeUnavailable,
    PerProcessUnsupported,
    ProcessMemory,
    select_probe,
    usable_budget_for,
)
from guardian.shared.model_fit.gpu_probe_nvml import NvmlProbe, WindowsCountersProbe
from guardian.shared.model_fit.windows_gpu_counters import combine, parse_instance

MIB = 1024 * 1024
LUID = "luid_0x00000000_0x00012370"
IGPU = "luid_0x00000000_0x0000abcd"


class FakeNvml:
    """The slice of pynvml the probe uses. Figures are the laptop's at idle."""

    class NVMLError(Exception):
        pass

    nvmlMemory_v2 = 0x02000028

    def __init__(self, count=1, driver_model=0, display=(1, 1), v2=True, processes=()):
        self.count, self.driver_model, self.display, self.v2 = count, driver_model, display, v2
        self.processes = list(processes)
        self.init_error = None
        self.inits = self.shutdowns = 0

    def nvmlInit(self):
        if self.init_error:
            raise self.NVMLError(self.init_error)
        self.inits += 1

    def nvmlShutdown(self):
        self.shutdowns += 1

    def nvmlSystemGetDriverVersion(self):
        return "617.14"

    def nvmlDeviceGetCount(self):
        return self.count

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetName(self, handle):
        return b"NVIDIA GeForce RTX 5070 Ti Laptop GPU"

    def nvmlDeviceGetUUID(self, handle):
        return f"GPU-{handle}"

    def nvmlDeviceGetMemoryInfo(self, handle, version=None):
        if version is not None and not self.v2:
            raise self.NVMLError("Function Not Found")
        fields = {"total": 12820938752, "free": 12064002048, "used": 460189696}
        if version is not None:
            fields["reserved"] = 296747008
        return SimpleNamespace(**fields)

    def nvmlDeviceGetDriverModel(self, handle):
        if self.driver_model is None:
            raise self.NVMLError("Not Supported")
        return [self.driver_model, self.driver_model]

    def _display(self, which):
        if self.display[which] is None:
            raise self.NVMLError("Not Supported")
        return self.display[which]

    def nvmlDeviceGetDisplayActive(self, handle):
        return self._display(0)

    def nvmlDeviceGetDisplayMode(self, handle):
        return self._display(1)

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return [SimpleNamespace(pid=p, usedGpuMemory=u) for p, u in self.processes]

    def nvmlDeviceGetGraphicsRunningProcesses(self, handle):
        return []


class FakeCounters:
    def __init__(self, reading=None, error=None):
        self.reading, self.error, self.closed = reading or {}, error, False

    def read(self):
        if self.error:
            raise OSError(self.error)
        return self.reading

    def close(self):
        self.closed = True


# ------------------------------------------------------------------ FakeProbe and the budget


def test_fake_probe_defaults_to_the_laptop_at_idle():
    probe = FakeProbe.single()
    # The SP-1 rule: 12,064 free - 200 headroom - 1,282 display margin -> 10,500
    assert usable_budget_for(probe) == 10500
    assert probe.devices()[0].backend == "fake"


def test_fake_probe_scripted_processes_and_unknown_pids_read_zero():
    probe = FakeProbe.single()
    probe.set_process(0, ProcessMemory(4242, 7950.0, 12.0))
    got = probe.process_memory(0, [4242, 7])
    assert got[4242].dedicated_mb == 7950.0 and got[7].dedicated_mb == 0.0
    probe.remove_process(0, 4242)
    assert probe.process_memory(0, [4242])[4242].dedicated_mb == 0.0


def test_fake_probe_whole_card_refuses_per_process_reads():
    probe = FakeProbe.single(attribution=WHOLE_CARD)
    with pytest.raises(PerProcessUnsupported):
        probe.process_memory(0, [1])


def test_fake_probe_memory_can_change_between_reads():
    probe = FakeProbe.single(total_mb=24000, free_mb=23500, drives_display=False)
    assert usable_budget_for(probe) == 23000
    probe.set_memory(0, GpuMemory(24000, 15000, 9000, 0))
    assert usable_budget_for(probe) == 14500


def test_budget_for_an_unknown_index_is_an_error():
    with pytest.raises(ValueError):
        usable_budget_for(FakeProbe.single(), index=3)


def test_probe_is_a_context_manager():
    with FakeProbe.single() as probe:
        pass
    assert probe.closed


# ------------------------------------------------------------------ NvmlProbe


def test_nvml_device_and_memory_v2():
    probe = NvmlProbe(FakeNvml(), "Windows", wsl=False)
    (device,) = probe.devices()
    assert device.name == "NVIDIA GeForce RTX 5070 Ti Laptop GPU"  # bytes decoded
    assert device.uuid == "GPU-0" and device.driver_version == "617.14"
    assert device.total_mb == pytest.approx(12820.94, abs=0.01)
    mem = probe.memory(0)
    assert mem.free_mb == pytest.approx(12064.0, abs=0.01)
    assert mem.reserved_mb == pytest.approx(296.75, abs=0.01)


def test_nvml_memory_falls_back_to_v1_without_reserved():
    mem = NvmlProbe(FakeNvml(v2=False), "Linux", wsl=False).memory(0)
    assert mem.reserved_mb is None and mem.free_mb == pytest.approx(12064.0, abs=0.01)


def test_wddm_counts_as_a_display_even_with_no_display_active():
    nvml = FakeNvml(driver_model=0, display=(0, 0))
    assert NvmlProbe(nvml, "Windows", wsl=False).devices()[0].drives_display


def test_tcc_on_windows_uses_the_display_flags():
    nvml = FakeNvml(driver_model=1, display=(0, 0))
    assert not NvmlProbe(nvml, "Windows", wsl=False).devices()[0].drives_display


@pytest.mark.parametrize(
    "display, expected",
    [((0, 0), False), ((0, 1), True), ((1, None), True), ((None, 0), False), ((None, None), True)],
)
def test_linux_display_flags_and_the_conservative_default(display, expected):
    probe = NvmlProbe(FakeNvml(display=display), "Linux", wsl=False)
    assert probe.devices()[0].drives_display is expected


def test_linux_attributes_per_process():
    nvml = FakeNvml(processes=[(100, 7950 * 10**6), (200, 1357 * 10**6)])
    probe = NvmlProbe(nvml, "Linux", wsl=False)
    assert probe.attribution == PER_PROCESS
    got = probe.process_memory(0, [100, 300])
    assert got[100].dedicated_mb == 7950 and got[100].shared_mb is None
    assert got[300].dedicated_mb == 0


def test_linux_process_nvml_cant_size_is_refused_not_zero():
    probe = NvmlProbe(FakeNvml(processes=[(100, None)]), "Linux", wsl=False)
    with pytest.raises(PerProcessUnsupported):
        probe.process_memory(0, [100])


@pytest.mark.parametrize("system, wsl", [("Windows", False), ("Linux", True)])
def test_wddm_and_wsl_read_the_whole_card_only(system, wsl):
    probe = NvmlProbe(FakeNvml(processes=[(100, None)]), system, wsl=wsl)
    assert probe.attribution == WHOLE_CARD
    with pytest.raises(PerProcessUnsupported):
        probe.process_memory(0, [100])


def test_nvml_without_a_driver_is_unavailable():
    nvml = FakeNvml()
    nvml.init_error = "Driver Not Loaded"
    with pytest.raises(GpuProbeUnavailable, match="Driver Not Loaded"):
        NvmlProbe(nvml, "Linux", wsl=False)


def test_nvml_with_no_gpu_is_unavailable_and_shuts_down():
    nvml = FakeNvml(count=0)
    with pytest.raises(GpuProbeUnavailable, match="no NVIDIA GPU"):
        NvmlProbe(nvml, "Linux", wsl=False)
    assert nvml.shutdowns == 1


def test_nvml_close_is_idempotent_and_rejects_bad_index():
    nvml = FakeNvml()
    probe = NvmlProbe(nvml, "Linux", wsl=False)
    with pytest.raises(ValueError):
        probe.memory(1)
    probe.close()
    probe.close()
    assert nvml.shutdowns == 1


# ------------------------------------------------------------------ Windows counters


def test_counter_instance_names():
    assert parse_instance(f"pid_12876_{LUID}_phys_0") == (12876, LUID)
    upper_hex = "pid_1_luid_0x00000000_0x0001ABCD_phys_1"
    assert parse_instance(upper_hex) == (1, "luid_0x00000000_0x0001abcd")
    assert parse_instance("_Total") is None


def test_combine_sums_physical_parts_and_skips_unknown_names():
    dedicated = {f"pid_5_{LUID}_phys_0": 100, f"pid_5_{LUID}_phys_1": 50, "_Total": 999}
    shared = {f"pid_5_{LUID}_phys_0": 7, f"pid_6_{LUID}_phys_0": 3}
    assert combine(dedicated, shared) == {(5, LUID): (150, 7), (6, LUID): (0, 3)}


def _windows_probe(reading=None, error=None):
    return WindowsCountersProbe(
        NvmlProbe(FakeNvml(), "Windows", wsl=False), FakeCounters(reading, error)
    )


def test_windows_probe_takes_the_adapter_holding_the_most():
    reading = {
        (100, LUID): (7950 * 10**6, 20 * 10**6),
        (100, IGPU): (64 * 10**6, 900 * 10**6),  # the integrated GPU
    }
    got = _windows_probe(reading).process_memory(0, [100, 101])
    assert got[100] == ProcessMemory(100, 7950.0, 20.0)
    assert got[101] == ProcessMemory(101, 0.0, 0.0)


def test_windows_probe_counter_failure_is_unavailable():
    with pytest.raises(GpuProbeUnavailable, match="counters"):
        _windows_probe(error="PDH collect failed").process_memory(0, [1])


def test_windows_probe_close_closes_both():
    probe = _windows_probe()
    probe.close()
    assert probe._counters.closed and probe._nvml_probe._open is False


# ------------------------------------------------------------------ select_probe


def test_select_on_macos_is_unavailable():
    with pytest.raises(GpuProbeUnavailable, match="Darwin"):
        select_probe("Darwin", nvml_loader=FakeNvml)


def test_select_without_nvidia_ml_py_is_unavailable():
    def missing():
        raise ImportError("No module named 'pynvml'")

    with pytest.raises(GpuProbeUnavailable, match="nvidia-ml-py"):
        select_probe("Linux", nvml_loader=missing)


def test_select_on_linux_is_nvml(monkeypatch):
    monkeypatch.setattr("guardian.shared.model_fit.gpu_probe_nvml.is_wsl", lambda: False)
    probe = select_probe("Linux", nvml_loader=FakeNvml)
    assert isinstance(probe, NvmlProbe) and probe.attribution == PER_PROCESS


def test_select_on_windows_adds_the_counters():
    probe = select_probe("Windows", nvml_loader=FakeNvml, counters_factory=FakeCounters)
    assert isinstance(probe, WindowsCountersProbe) and probe.attribution == PER_PROCESS


def test_select_on_windows_without_counters_reads_the_whole_card():
    def no_counters():
        raise OSError("PDH add failed: 0xC0000BB8")

    probe = select_probe("Windows", nvml_loader=FakeNvml, counters_factory=no_counters)
    assert isinstance(probe, NvmlProbe) and probe.attribution == WHOLE_CARD


def test_select_with_several_gpus_on_windows_reads_the_whole_card():
    probe = select_probe(
        "Windows", nvml_loader=lambda: FakeNvml(count=2), counters_factory=FakeCounters
    )
    assert isinstance(probe, NvmlProbe) and probe.attribution == WHOLE_CARD


# ------------------------------------------------------------------ the real card, when present


def _real_probe():
    try:
        return select_probe()
    except GpuProbeUnavailable as exc:
        pytest.skip(f"no supported GPU here: {exc}")


def test_real_card_reads_consistently():
    with _real_probe() as probe:
        (device, *_) = probe.devices()
        mem = probe.memory(device.index)
        assert mem.total_mb == pytest.approx(device.total_mb)
        assert 0 < mem.free_mb <= mem.total_mb
        assert usable_budget_for(probe, device.index) >= 0
        if platform.system() == "Windows" and probe.attribution == PER_PROCESS:
            assert probe.process_memory(device.index, [0])[0].dedicated_mb == 0
