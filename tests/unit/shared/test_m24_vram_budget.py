# component: m24_test_suite
# role: published_vram_budget_verification
# consumes: guardian/shared/vram_budget.py, guardian/shared/hardware_scheduler.py
# produces: pytest_m24_sub5_bug1_sub3_budget_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SUB-3, decision D15 (close-out A7): the model host
publishes the per-machine budget in Redis, and every HardwareScheduler uses
it; without one, the fixed USABLE_MB applies as before."""

import fakeredis
import pytest

from guardian.shared import vram_budget
from guardian.shared.hardware_scheduler import (
    TIER_EXCLUSIVE,
    TIER_SHARED,
    USABLE_MB,
    HardwareScheduler,
)
from guardian.shared.vram_budget import (
    BUDGET_KEY,
    DOES_NOT_FIT,
    FITS,
    FITS_KEY,
    PublishedFit,
    clear_usable_mb,
    publish_fits,
    publish_usable_mb,
    published_fit,
    published_usable_mb,
)


@pytest.fixture
def redis_client():
    return fakeredis.FakeStrictRedis()


def test_publish_read_and_clear(redis_client):
    assert published_usable_mb(redis_client) is None
    publish_usable_mb(redis_client, 10600)
    assert published_usable_mb(redis_client) == 10600
    clear_usable_mb(redis_client)
    assert published_usable_mb(redis_client) is None


@pytest.mark.parametrize("bad", ["abc", "-5", "99999999999", ""])
def test_an_unusable_published_budget_is_ignored(redis_client, bad):
    redis_client.set(BUDGET_KEY, bad)
    assert published_usable_mb(redis_client) is None
    assert HardwareScheduler(redis_client).usable_mb() == USABLE_MB


@pytest.mark.parametrize("bad", [True, 1.5, -1, 2_000_000])
def test_publishing_an_invalid_budget_raises(redis_client, bad):
    with pytest.raises(ValueError):
        publish_usable_mb(redis_client, bad)


def test_the_cumulative_budget_is_the_published_one(redis_client):
    publish_usable_mb(redis_client, 5000)
    scheduler = HardwareScheduler(redis_client)
    assert scheduler.usable_mb() == 5000
    assert scheduler.acquire_vram_lock("a", required_vram_mb=3000, tier=TIER_SHARED)
    assert not scheduler.acquire_vram_lock("b", required_vram_mb=2500, tier=TIER_SHARED)
    assert not scheduler.would_reserve("b", 2500, TIER_SHARED)
    assert scheduler.would_reserve("b", 2500, TIER_SHARED, releasing=["a"])
    clear_usable_mb(redis_client)  # back to the fixed 10,000 MB
    assert scheduler.acquire_vram_lock("b", required_vram_mb=2500, tier=TIER_SHARED)


def test_a_larger_machine_allows_a_reservation_over_the_fixed_10_gb(redis_client):
    scheduler = HardwareScheduler(redis_client)
    assert not scheduler.acquire_vram_lock("big", required_vram_mb=12000, tier=TIER_EXCLUSIVE)
    publish_usable_mb(redis_client, 20700)  # a 24 GB headless card
    assert scheduler.acquire_vram_lock("big", required_vram_mb=12000, tier=TIER_EXCLUSIVE)
    scheduler.release_vram_lock("big")


def test_published_fits_replace_each_other_whole(redis_client):
    fits = PublishedFit("my-model", FITS, 9700, TIER_EXCLUSIVE)
    publish_fits(redis_client, [fits, PublishedFit("too-big", DOES_NOT_FIT, suggestion="Q3")])
    assert published_fit(redis_client, "my-model") == fits
    assert published_fit(redis_client, "too-big").suggestion == "Q3"
    publish_fits(redis_client, [fits])
    assert published_fit(redis_client, "too-big") is None
    publish_fits(redis_client, [])
    assert not redis_client.exists(FITS_KEY)


def test_an_unusable_published_fit_is_ignored(redis_client):
    redis_client.hset(FITS_KEY, "m", "{not json")
    redis_client.hset(FITS_KEY, "n", '{"model_key": "n", "verdict": "fits"}')  # no reservation
    redis_client.hset(FITS_KEY, "o", '{"model_key": "other", "verdict": "does_not_fit"}')
    assert published_fit(redis_client, "m") is None
    assert published_fit(redis_client, "n") is None
    assert published_fit(redis_client, "o") is None  # stored under the wrong key


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_key": "", "verdict": FITS, "reservation_mb": 1, "tier": TIER_SHARED},
        {"model_key": "m", "verdict": FITS, "reservation_mb": 0, "tier": TIER_SHARED},
        {"model_key": "m", "verdict": FITS, "reservation_mb": 100, "tier": "gold"},
        {"model_key": "m", "verdict": "maybe"},
    ],
)
def test_invalid_published_fits_raise(kwargs):
    with pytest.raises(ValueError):
        PublishedFit(**kwargs)


def test_llm_client_resolves_this_machines_published_result_first(redis_client):
    """D14 (close-out A2): the published registry result, then the table."""
    from guardian.shared.llm_client import local_reservation

    teacher = "qwen3-14b@q4_k_s"
    assert local_reservation(teacher, redis_client=redis_client) == (9700, TIER_EXCLUSIVE)
    publish_fits(redis_client, [PublishedFit(teacher, FITS, 9500, TIER_EXCLUSIVE)])
    assert local_reservation(teacher, redis_client=redis_client) == (9500, TIER_EXCLUSIVE)
    assert local_reservation(teacher) == (9700, TIER_EXCLUSIVE)  # no Redis: the table
    publish_fits(redis_client, [PublishedFit("new-model", FITS, 4200, TIER_SHARED)])
    assert local_reservation("new-model", redis_client=redis_client) == (4200, TIER_SHARED)


def test_llm_client_refuses_a_model_this_machine_refused(redis_client):
    from guardian.shared.llm_client import local_reservation

    publish_fits(redis_client, [PublishedFit("big", DOES_NOT_FIT, suggestion="big-Q3")])
    with pytest.raises(ValueError, match="try big-Q3"):
        local_reservation("big", redis_client=redis_client)
    with pytest.raises(ValueError, match="no measured VRAM reservation"):
        local_reservation("unknown", redis_client=redis_client)


def test_llm_client_checks_an_override_against_the_published_budget(redis_client):
    from guardian.shared.llm_client import local_reservation
    from guardian.shared.vram_scheduler import VramSafetyBufferExceeded

    with pytest.raises(VramSafetyBufferExceeded):
        local_reservation("m", 12.0, redis_client)  # over the fixed 10 GB
    publish_usable_mb(redis_client, 20700)
    assert local_reservation("m", 12.0, redis_client) == (12000, TIER_EXCLUSIVE)
    publish_usable_mb(redis_client, 5000)
    with pytest.raises(VramSafetyBufferExceeded):
        local_reservation("m", 6.0, redis_client)


def test_a_caller_override_cant_replace_the_hosts_reservation_or_tier(redis_client):
    """Phase 3 Q2: for a model the host has a result for, its reservation and
    effective tier are the host's, so an override is refused (a refusal stays
    a refusal); any other model's override reserves exclusive."""
    from guardian.shared.llm_client import local_reservation

    publish_fits(
        redis_client,
        [
            PublishedFit("hosted", FITS, 4200, TIER_EXCLUSIVE),
            PublishedFit("big", DOES_NOT_FIT, suggestion="big-Q3"),
        ],
    )
    with pytest.raises(ValueError, match="model host decides"):
        local_reservation("hosted", 2.0, redis_client)
    with pytest.raises(ValueError, match="try big-Q3"):
        local_reservation("big", 2.0, redis_client)
    assert local_reservation("hosted", redis_client=redis_client) == (4200, TIER_EXCLUSIVE)
    assert local_reservation("not-hosted", 2.0, redis_client) == (2000, TIER_EXCLUSIVE)


def test_the_module_names_its_keys():
    assert vram_budget.BUDGET_KEY == "vram_budget:usable_mb"  # its own namespace
    assert vram_budget.FITS_KEY == "model_fit:published"


def test_no_reservation_can_touch_the_published_budget(redis_client):
    # Reviews: the budget's key was inside the lock keys' namespace
    # (vram_lock:*), so a component named "usable_mb" could overwrite it.
    from guardian.shared.hardware_scheduler import TIER_SHARED, HardwareScheduler
    from guardian.shared.vram_budget import BUDGET_KEY, publish_usable_mb, published_usable_mb

    assert not BUDGET_KEY.startswith("vram_lock:")
    publish_usable_mb(redis_client, 10600)
    scheduler = HardwareScheduler(redis_client)
    assert scheduler.acquire_vram_lock("usable_mb", 1000, TIER_SHARED)
    assert scheduler.release_vram_lock("usable_mb")
    assert published_usable_mb(redis_client) == 10600


def test_a_zero_budget_is_never_a_limit(redis_client):
    # Third review: a published 0 refused all GPU work and crashed /metrics.
    from guardian.shared.hardware_scheduler import USABLE_MB, HardwareScheduler
    from guardian.shared.vram_budget import BUDGET_KEY, publish_usable_mb, published_usable_mb

    with pytest.raises(ValueError):
        publish_usable_mb(redis_client, 0)
    redis_client.set(BUDGET_KEY, "0")  # left by an older host
    assert published_usable_mb(redis_client) is None
    assert HardwareScheduler(redis_client).usable_mb() == USABLE_MB
