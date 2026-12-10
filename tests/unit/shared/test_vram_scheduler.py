"""Unit tests for the distributed Redis-backed VRAM scheduler.

Uses fakeredis instead of a live Redis server so these tests run in any
dev environment without a Redis dependency at test time. Production
code (guardian/shared/vram_scheduler.py) only depends on the standard
redis-py client interface (set/get/eval/pttl), and
fakeredis.FakeStrictRedis implements that same interface, so nothing
in vram_scheduler.py needs to know fakeredis exists.
"""

import time

import fakeredis
import pytest

from guardian.shared.vram_scheduler import (
    VramLockBusy,
    VramSafetyBufferExceeded,
    VramScheduler,
)


@pytest.fixture
def redis_client():
    return fakeredis.FakeStrictRedis()


def test_clean_lock_acquisition(redis_client):
    scheduler = VramScheduler(
        redis_client, component_name="ornith_worker", timeout_ms=5000, owner_id="owner-1"
    )
    assert scheduler.acquire() is True
    assert redis_client.get("vram_lock:ornith_worker") == b"owner-1"
    ttl_ms = redis_client.pttl("vram_lock:ornith_worker")
    assert 0 < ttl_ms <= 5000


def test_concurrent_acquisition_is_blocked(redis_client):
    first = VramScheduler(
        redis_client, component_name="ornith_worker", timeout_ms=5000, owner_id="owner-1"
    )
    second = VramScheduler(
        redis_client, component_name="ornith_worker", timeout_ms=5000, owner_id="owner-2"
    )

    assert first.acquire() is True
    assert second.acquire() is False

    with pytest.raises(VramLockBusy):
        with VramScheduler(
            redis_client, component_name="ornith_worker", timeout_ms=5000, owner_id="owner-3"
        ):
            pass


def test_lock_expires_after_timeout(redis_client):
    scheduler = VramScheduler(
        redis_client, component_name="ornith_worker", timeout_ms=50, owner_id="owner-1"
    )
    assert scheduler.acquire() is True

    time.sleep(0.2)

    other = VramScheduler(
        redis_client, component_name="ornith_worker", timeout_ms=5000, owner_id="owner-2"
    )
    assert other.acquire() is True


def test_atomic_release_rejects_mismatched_owner(redis_client):
    owner_a = VramScheduler(
        redis_client, component_name="ornith_worker", timeout_ms=50, owner_id="owner-a"
    )
    assert owner_a.acquire() is True

    time.sleep(0.2)

    owner_b = VramScheduler(
        redis_client, component_name="ornith_worker", timeout_ms=5000, owner_id="owner-b"
    )
    assert owner_b.acquire() is True

    # owner_a's lock already expired and owner_b now holds it. owner_a
    # releasing must be a no-op, never delete owner_b's lock.
    assert owner_a.release() is False
    assert redis_client.get("vram_lock:ornith_worker") == b"owner-b"

    assert owner_b.release() is True
    assert redis_client.get("vram_lock:ornith_worker") is None


def test_safety_buffer_blocks_oversized_request(redis_client):
    scheduler = VramScheduler(
        redis_client, component_name="qwen_teacher", required_vram_gb=11.0, timeout_ms=5000
    )
    with pytest.raises(VramSafetyBufferExceeded):
        scheduler.acquire()
    assert redis_client.get("vram_lock:qwen_teacher") is None


def test_shared_component_name_serializes_different_owners(redis_client):
    """Two different logical callers contending for the same physical GPU
    resource must pass the same component_name to be mutually exclusive."""
    teacher = VramScheduler(
        redis_client,
        component_name="rtx5070ti_gpu0",
        required_vram_gb=9.0,
        timeout_ms=5000,
        owner_id="teacher",
    )
    worker = VramScheduler(
        redis_client,
        component_name="rtx5070ti_gpu0",
        required_vram_gb=2.0,
        timeout_ms=5000,
        owner_id="worker",
    )

    assert teacher.acquire() is True
    assert worker.acquire() is False
    assert teacher.release() is True
    assert worker.acquire() is True


@pytest.mark.parametrize("required_vram_gb", [0, -1, -0.5])
def test_rejects_non_positive_required_vram_gb(redis_client, required_vram_gb):
    with pytest.raises(ValueError):
        VramScheduler(redis_client, component_name="c", required_vram_gb=required_vram_gb)


@pytest.mark.parametrize("timeout_ms", [0, -1])
def test_rejects_non_positive_timeout_ms(redis_client, timeout_ms):
    with pytest.raises(ValueError):
        VramScheduler(redis_client, component_name="c", timeout_ms=timeout_ms)
