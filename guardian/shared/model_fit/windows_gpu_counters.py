# component: shared_mimo_hub
# role: windows_gpu_process_memory_counters
# consumes: pdh.dll (Windows performance counters)
# produces: WindowsGpuCounters, parse_instance, combine
# db_role: none

"""Per-process GPU memory on Windows, from the "GPU Process Memory" performance
counters (HERA-024-SUB-5-BUG-1-SUB-1).

NVML reports per-process memory as N/A under the Windows display driver
model, so these counters are how the Windows probe attributes memory to the
runtime's processes. They're read through pdh.dll with ctypes: no PowerShell
(the SUB-4 spike's gpu_counters.ps1) and no extra dependency. A wildcard
counter is re-expanded on every collect, so processes started after the query
was opened show up.

Instances are named pid_<pid>_luid_<high>_<low>_phys_<n>; the LUID says which
adapter. Dedicated Usage is what the process holds in VRAM; Shared Usage is its
GPU allocations backed by system RAM.
"""

import ctypes
import re
import threading
from typing import Dict, Mapping, Optional, Tuple

DEDICATED = r"\GPU Process Memory(*)\Dedicated Usage"
SHARED = r"\GPU Process Memory(*)\Shared Usage"
PDH_FMT_LARGE = 0x00000400
PDH_MORE_DATA = 0x800007D2
PDH_NO_DATA = 0x800007D5
PDH_CSTATUS_VALID_DATA = 0
PDH_CSTATUS_NEW_DATA = 1
_READ_ATTEMPTS = 3
_INSTANCE = re.compile(r"^pid_(\d+)_(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_\d+$")

Key = Tuple[int, str]  # (pid, adapter LUID)


def parse_instance(name: str) -> Optional[Key]:
    """(pid, luid) from a counter instance name, or None for any other name."""
    match = _INSTANCE.match(name)
    return (int(match.group(1)), match.group(2).lower()) if match else None


def combine(dedicated: Mapping[str, int], shared: Mapping[str, int]) -> Dict[Key, Tuple[int, int]]:
    """(dedicated bytes, shared bytes) per (pid, luid), summed over the
    adapter's physical parts. Unrecognised instance names are skipped."""
    out: Dict[Key, Tuple[int, int]] = {}
    for column, counter in enumerate((dedicated, shared)):
        for name, value in counter.items():
            key = parse_instance(name)
            if key is None:
                continue
            both = list(out.get(key, (0, 0)))
            both[column] += max(0, int(value))
            out[key] = (both[0], both[1])
    return out


class _Value(ctypes.Structure):  # PDH_FMT_COUNTERVALUE, read as largeValue
    _fields_ = [("CStatus", ctypes.c_ulong), ("largeValue", ctypes.c_longlong)]


class _Item(ctypes.Structure):  # PDH_FMT_COUNTERVALUE_ITEM_W
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _Value)]


def _check(status: int, what: str) -> None:
    if status & 0xFFFFFFFF:
        raise OSError(f"PDH {what} failed: 0x{status & 0xFFFFFFFF:08X}")


class WindowsGpuCounters:
    """One open PDH query over both counters. Raises OSError when the counters
    aren't available (not Windows, an old build, or a restricted account)."""

    def __init__(self):
        windll = getattr(ctypes, "WinDLL", None)
        if windll is None:
            raise OSError("GPU performance counters exist only on Windows")
        self._pdh = windll("pdh")
        for fn in (
            "PdhOpenQueryW",
            "PdhAddEnglishCounterW",
            "PdhCollectQueryData",
            "PdhGetFormattedCounterArrayW",
            "PdhCloseQuery",
        ):
            getattr(self._pdh, fn).restype = ctypes.c_long
        self._lock = threading.Lock()
        self._query = ctypes.c_void_p()
        _check(self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)), "open")
        self._counters = []
        try:
            for path in (DEDICATED, SHARED):
                handle = ctypes.c_void_p()
                status = self._pdh.PdhAddEnglishCounterW(
                    self._query, ctypes.c_wchar_p(path), None, ctypes.byref(handle)
                )
                _check(status, f"add {path}")
                self._counters.append(handle)
            self.read()  # fails here, not mid-measurement, if the counters don't exist
        except OSError:
            self.close()
            raise

    def read(self) -> Dict[Key, Tuple[int, int]]:
        """(dedicated bytes, shared bytes) per (pid, luid), now."""
        with self._lock:
            if self._query is None:
                raise OSError("the PDH query is closed")
            _check(self._pdh.PdhCollectQueryData(self._query), "collect")
            dedicated, shared = (self._array(c) for c in self._counters)
        return combine(dedicated, shared)

    def _array(self, counter: ctypes.c_void_p) -> Dict[str, int]:
        for _ in range(_READ_ATTEMPTS):  # instances can appear between the two calls
            size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
            status = self._pdh.PdhGetFormattedCounterArrayW(
                counter, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None
            )
            status &= 0xFFFFFFFF
            if status == PDH_NO_DATA or (status == 0 and size.value == 0):
                return {}
            if status != PDH_MORE_DATA:
                _check(status, "size the counter array")
            buffer = ctypes.create_string_buffer(size.value)
            status = self._pdh.PdhGetFormattedCounterArrayW(
                counter, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buffer
            )
            if status & 0xFFFFFFFF == PDH_MORE_DATA:
                continue
            _check(status, "read the counter array")
            items = ctypes.cast(buffer, ctypes.POINTER(_Item))
            return {
                items[i].szName: items[i].FmtValue.largeValue
                for i in range(count.value)
                if items[i].FmtValue.CStatus in (PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA)
            }
        raise OSError("PDH counter array kept growing while being read")

    def close(self) -> None:
        with self._lock:
            if self._query is not None:
                self._pdh.PdhCloseQuery(self._query)
                self._query = None
