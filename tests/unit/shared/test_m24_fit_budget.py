# component: m24_test_suite
# role: per_machine_vram_budget_verification
# consumes: guardian/shared/model_fit/budget.py
# produces: pytest_m24_sub5_bug1_sp1_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SP-1: the per-machine usable VRAM budget rule."""

import math

import pytest

from guardian.shared.model_fit.budget import usable_budget_mb

MIB = 1024 * 1024 / 1_000_000
LAPTOP_TOTAL_MB = 12227 * MIB  # nvidia-smi Total, driver 617.14
LAPTOP_FREE_MB = 11593 * MIB  # at idle: 283 MiB reserved, 352 MiB used


def test_laptop_at_idle():
    # 12,156 free - 200 headroom - 1,282 margin = 10,674 -> 10,600
    assert usable_budget_mb(LAPTOP_TOTAL_MB, LAPTOP_FREE_MB, drives_display=True) == 10600


def test_laptop_with_the_busiest_idle_seen():
    # the SUB-4 spike's 597 MB idle: 245 MB less free than today
    assert usable_budget_mb(LAPTOP_TOTAL_MB, LAPTOP_FREE_MB - 245, True) == 10400


def test_budget_stays_below_what_one_process_could_hold():
    # SP-1: one process held 11,999 MB before the driver started spilling.
    assert usable_budget_mb(LAPTOP_TOTAL_MB, LAPTOP_FREE_MB, True) < 11999


def test_headless_gpu_keeps_a_smaller_margin():
    assert usable_budget_mb(24000, 23500, drives_display=False) == 23000


def test_scales_with_the_card():
    small = usable_budget_mb(8000, 7500, True)
    large = usable_budget_mb(24000, 23500, True)
    assert small == 6500 and large == 20900


def test_never_negative():
    assert usable_budget_mb(4000, 100, True) == 0


@pytest.mark.parametrize(
    "total, free",
    [(-1, 0), (1000, -1), (math.inf, 10), (1000, math.nan), (True, 10), ("12", 10), (1000, 1001)],
)
def test_invalid_inputs_raise(total, free):
    with pytest.raises(ValueError):
        usable_budget_mb(total, free, True)
