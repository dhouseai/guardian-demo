# component: shared_test_suite
# role: renewable_gpu_lease_verification_gate
# consumes: guardian/shared/gpu_lease.py, guardian/shared/hardware_scheduler.py,
#           guardian/shared/vram_scheduler.py, guardian/shared/llm_client.py
# produces: pytest_results
# db_role: none

"""HERA-024-SUB-6A: renewable GPU leases (the Section 6 Part A plan of
the SUB-6 ticket, not in this repository). Leases here are 600 ms, and every
timing is derived from that with wide margins, so a slow runner delays a
renewal without failing the test: HOLD_S outlives three leases, and a
renewal is due every 200 ms."""

import threading
import time

import fakeredis
import pytest
import redis

from guardian.shared.constants import LOCAL_GPU_RESOURCE_NAME
from guardian.shared.gpu_lease import (
    FIT_CHECK_MAX_HOLD_S,
    REQUEST_MAX_HOLD_S,
    STOP_JOIN_TIMEOUT_S,
    GpuLease,
)
from guardian.shared.hardware_scheduler import (
    TIER_EXCLUSIVE,
    HardwareScheduler,
    hardware_vram_lock,
)
from guardian.shared.llm_client import LLMClient
from guardian.shared.model_reservations import WORKER_RESERVATION
from guardian.shared.vram_scheduler import VramScheduler

LEASE_MS = 600
LEASE_S = LEASE_MS / 1000
HOLD_S = 3.5 * LEASE_S
# Generous upper bound for anything expected within about one lease.
PATIENCE_S = 5 * LEASE_S
GPU_KEY = f"vram_lock:{LOCAL_GPU_RESOURCE_NAME}"
RESERVATIONS_KEY = "vram_lock:active_reservations"


@pytest.fixture
def redis_client():
    return fakeredis.FakeStrictRedis()


def _wait_until(predicate, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _competitor_acquires(redis_client):
    competitor = HardwareScheduler(redis_client)
    return lambda: competitor.acquire_vram_lock("pg_b", 2000, tier=TIER_EXCLUSIVE)


def _refused_throughout(redis_client, seconds: float) -> bool:
    """A competing Tier 1 acquire, retried for `seconds`, never succeeds."""
    return not _wait_until(_competitor_acquires(redis_client), seconds)


def _fake_openai_response():
    return (
        b'{"choices": [{"message": {"content": "hello"}}],'
        b' "usage": {"prompt_tokens": 10, "completion_tokens": 5}}'
    )


def _local_chat(redis_client, transport=None):
    return LLMClient(
        redis_client,
        base_url="http://localhost:8000",
        api_key="",
        transport=transport or (lambda url, body, headers: (200, _fake_openai_response())),
    ).chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model=WORKER_RESERVATION.model_key,
        component_name="test_caller",
    )


def _record_started_holds(monkeypatch) -> list:
    """max_hold_s of every lease whose heartbeat starts."""
    started = []
    real_start = GpuLease.start

    def spy(self):
        started.append(self.max_hold_s)
        return real_start(self)

    monkeypatch.setattr(GpuLease, "start", spy)
    return started


def test_renew_extends_only_own_lease(redis_client):
    owner = VramScheduler(redis_client, component_name="gpu", timeout_ms=1000)
    assert owner.renew() is False  # nothing acquired yet

    assert owner.acquire()
    redis_client.pexpire("vram_lock:gpu", 100)
    assert owner.renew() is True
    assert redis_client.pttl("vram_lock:gpu") > 500

    redis_client.set("vram_lock:gpu", "someone-else", px=200)
    assert owner.renew() is False
    assert redis_client.get("vram_lock:gpu") == b"someone-else"
    assert redis_client.pttl("vram_lock:gpu") <= 200


def test_heartbeat_keeps_long_hold_alive(redis_client):
    holder = HardwareScheduler(redis_client)

    with hardware_vram_lock(holder, "pg_a", 2000, lease_ms=LEASE_MS) as lease:
        assert lease.is_renewing
        assert _refused_throughout(redis_client, HOLD_S)
        assert redis_client.get(GPU_KEY) is not None
        assert list(HardwareScheduler(redis_client).get_active_reservations()) == ["pg_a"]

    assert lease.lease_lost is False
    assert not lease.is_renewing
    assert redis_client.get(GPU_KEY) is None
    assert redis_client.hgetall(RESERVATIONS_KEY) == {}


def test_without_heartbeat_lease_expires(redis_client):
    """The SUB-5 gap: an unrenewed lease lapses mid-hold and a competitor
    gets the GPU. The late release must not remove the competitor's hold."""
    holder = HardwareScheduler(redis_client)
    competitor = HardwareScheduler(redis_client)

    with hardware_vram_lock(holder, "pg_a", 2000, lease_ms=LEASE_MS, heartbeat=False) as lease:
        assert not lease.is_renewing
        assert _wait_until(
            lambda: competitor.acquire_vram_lock("pg_b", 2000, tier=TIER_EXCLUSIVE), PATIENCE_S
        )

    assert lease.lease_lost is True
    assert redis_client.get(GPU_KEY) is not None
    assert list(competitor.get_active_reservations()) == ["pg_b"]
    assert competitor.release_vram_lock("pg_b") is True


def test_crash_still_self_heals(redis_client):
    holder = HardwareScheduler(redis_client)

    with hardware_vram_lock(holder, "pg_a", 2000, lease_ms=LEASE_MS) as lease:
        lease.stop()  # the heartbeat dies, as it would with its process
        stopped = time.monotonic()
        assert _wait_until(_competitor_acquires(redis_client), PATIENCE_S)
        assert time.monotonic() - stopped < LEASE_S + 0.5
        # The competitor's acquire reconciled the dead holder's entry away.
        assert list(HardwareScheduler(redis_client).get_active_reservations()) == ["pg_b"]


def test_max_hold_stops_renewal(redis_client):
    holder = HardwareScheduler(redis_client)

    max_hold_s = 1.5 * LEASE_S
    with hardware_vram_lock(
        holder, "pg_a", 2000, lease_ms=LEASE_MS, max_hold_s=max_hold_s
    ) as lease:
        started = time.monotonic()
        assert _wait_until(_competitor_acquires(redis_client), 2 * PATIENCE_S)
        # Renewed past a single lease, up to max_hold_s, then left to expire.
        assert time.monotonic() - started >= max_hold_s
        assert lease.max_hold_reached is True
        assert not lease.is_renewing

    assert lease.lease_lost is True


@pytest.mark.parametrize("max_hold_s", [0, -1])
def test_max_hold_must_be_positive(redis_client, max_hold_s):
    holder = HardwareScheduler(redis_client)
    with pytest.raises(ValueError):
        with hardware_vram_lock(holder, "pg_a", 2000, max_hold_s=max_hold_s):
            pass
    assert redis_client.hgetall(RESERVATIONS_KEY) == {}


def test_r3_maximum_holds():
    assert REQUEST_MAX_HOLD_S == 15 * 60
    assert FIT_CHECK_MAX_HOLD_S == 30 * 60


def test_every_request_hold_defaults_to_the_request_limit(redis_client, monkeypatch):
    """R3 for all callers: hardware_vram_lock and local chat calls stop
    renewing after 15 minutes unless told otherwise."""
    started = _record_started_holds(monkeypatch)

    with hardware_vram_lock(HardwareScheduler(redis_client), "pg_a", 2000):
        pass
    _local_chat(redis_client)

    assert started == [REQUEST_MAX_HOLD_S] * 2


def test_failed_heartbeat_start_releases_the_lock(redis_client, monkeypatch):
    def cannot_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(GpuLease, "start", cannot_start)

    with pytest.raises(RuntimeError):
        with hardware_vram_lock(HardwareScheduler(redis_client), "pg_a", 2000):
            pass
    assert redis_client.get(GPU_KEY) is None
    assert redis_client.hgetall(RESERVATIONS_KEY) == {}


def test_release_does_not_wait_a_lease_for_a_hung_renewal(redis_client, monkeypatch):
    in_renewal, unblock = threading.Event(), threading.Event()

    def hung(self, component_name):
        in_renewal.set()
        unblock.wait(10)
        return False

    monkeypatch.setattr(HardwareScheduler, "renew_vram_lock", hung)
    holder = HardwareScheduler(redis_client)
    try:
        # A 4.5 s lease: the first renewal is due at 1.5 s.
        with hardware_vram_lock(holder, "pg_a", 2000, lease_ms=4500) as lease:
            assert in_renewal.wait(5)
            exiting = time.monotonic()
        assert time.monotonic() - exiting < STOP_JOIN_TIMEOUT_S + 0.5
    finally:
        unblock.set()

    # Released normally; the hung renewal's late False is ignored.
    assert redis_client.get(GPU_KEY) is None
    assert redis_client.hgetall(RESERVATIONS_KEY) == {}
    assert lease.lease_lost is False


def test_lease_lost_is_reported(redis_client):
    holder = HardwareScheduler(redis_client)

    with hardware_vram_lock(holder, "pg_a", 2000, lease_ms=LEASE_MS) as lease:
        redis_client.delete(GPU_KEY)  # e.g. an operator cleared it
        assert _wait_until(lambda: lease.lease_lost, PATIENCE_S)
        assert _wait_until(lambda: not lease.is_renewing, PATIENCE_S)

    assert lease.lease_lost is True


def test_llm_client_finishes_and_flags_a_lost_lease(redis_client):
    """R4: the work completes, and the response says the lease was lost."""

    def transport(url, body_bytes, headers):
        for key in redis_client.scan_iter("vram_lock:llm_*"):
            redis_client.delete(key)
        return 200, _fake_openai_response()

    response = _local_chat(redis_client, transport)

    assert response.content == "hello"
    assert response.vram_lease_lost is True
    assert response.as_metadata_envelope()["vram_lease_lost"] is True
    assert redis_client.hgetall(RESERVATIONS_KEY) == {}


def test_llm_client_held_lease_is_not_flagged(redis_client):
    response = _local_chat(redis_client)

    assert response.vram_lease_lost is False
    assert "vram_lease_lost" not in response.as_metadata_envelope()


def test_redis_blip_retried(redis_client, monkeypatch):
    """D-2d (R-37): a 2,000 ms lease, not LEASE_MS. On WSL the retry after the
    blip sometimes missed a 600 ms lease (2 failures in 13 runs)."""
    lease_ms = 2000
    real = HardwareScheduler.renew_vram_lock
    calls = []

    def flaky(self, component_name):
        calls.append(component_name)
        if len(calls) == 1:
            raise redis.exceptions.ConnectionError("blip")
        return real(self, component_name)

    monkeypatch.setattr(HardwareScheduler, "renew_vram_lock", flaky)
    holder = HardwareScheduler(redis_client)

    with hardware_vram_lock(holder, "pg_a", 2000, lease_ms=lease_ms) as lease:
        assert _refused_throughout(redis_client, 3.5 * lease_ms / 1000)

    assert len(calls) > 2
    assert lease.lease_lost is False


def test_redis_outage_longer_than_a_lease_is_lost(redis_client, monkeypatch):
    def down(self, component_name):
        raise redis.exceptions.ConnectionError("down")

    monkeypatch.setattr(HardwareScheduler, "renew_vram_lock", down)
    holder = HardwareScheduler(redis_client)

    with hardware_vram_lock(holder, "pg_a", 2000, lease_ms=LEASE_MS) as lease:
        assert _wait_until(lambda: lease.lease_lost, PATIENCE_S)
        assert _wait_until(lambda: not lease.is_renewing, PATIENCE_S)
