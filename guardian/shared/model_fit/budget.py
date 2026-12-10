# component: shared_mimo_hub
# role: per_machine_vram_budget_rule
# consumes: none
# produces: usable_budget_mb, DRIVER_HEADROOM_MB, DISPLAY_MARGIN_FRACTION
# db_role: none

"""The per-machine usable VRAM budget (HERA-024-SUB-5-BUG-1-SP-1).

HERA's authoritative VRAM budget (HERA-024 D15; Phase 3 Q1). The model host
applies it through the GPU probe (gpu_probe.usable_budget_for) and publishes
the result (vram_budget), which every service reserves against. The fixed
hardware_scheduler.USABLE_MB (a nominal 12 GB minus a 2 GB buffer = 10,000
MB), which doesn't scale to other cards and ignores what else the machine has
on its GPU, is only the fallback when nothing is published, and the
table-row import cap (model_reservations).

The rule, from the SP-1 spike (a measurement run whose script and results
aren't in this repository):

    budget = free at idle - driver headroom - desktop margin

- free at idle: the driver's own free figure (total - reserved - used), read
  while HERA holds nothing on the GPU. The driver's reservation (283 MiB on
  the laptop) and the desktop's current use are already out of it.
- driver headroom, 200 MB: on Windows the driver started backing a process's
  allocations with system RAM once about 140 MB was still free; nothing
  failed, which is why a spill must never be relied on to show itself.
- desktop margin: room for other programs to grow after the budget is read.
  On a GPU that drives a display it's 10% of total VRAM (1,282 MB on the
  laptop, about four times the 340 MB swing seen in idle use across the
  spikes); on a headless GPU it's 250 MB, pending SP-1's Linux half (Q5).

Fragmentation needs no allowance: the spike fitted a 5.6 GiB block into
memory freed as alternating 128 MiB chunks.
"""

import math

DRIVER_HEADROOM_MB = 200
DISPLAY_MARGIN_FRACTION = 0.10
HEADLESS_MARGIN_MB = 250
ROUND_DOWN_TO_MB = 100


def usable_budget_mb(total_mb: float, free_mb: float, drives_display: bool) -> int:
    """What HERA may reserve on this GPU, in MB (10^6 bytes), rounded down to
    100 MB and never negative. total_mb and free_mb come from the driver
    (NVML: total, and free = total - reserved - used) while HERA holds
    nothing on the GPU."""
    for name, value in (("total_mb", total_mb), ("free_mb", free_mb)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    if free_mb > total_mb:
        raise ValueError(f"free_mb ({free_mb}) can't exceed total_mb ({total_mb})")
    margin = total_mb * DISPLAY_MARGIN_FRACTION if drives_display else HEADLESS_MARGIN_MB
    budget = free_mb - DRIVER_HEADROOM_MB - margin
    return max(0, int(budget // ROUND_DOWN_TO_MB) * ROUND_DOWN_TO_MB)
