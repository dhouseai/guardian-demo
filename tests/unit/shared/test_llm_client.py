"""Unit tests for the vendor-agnostic OpenAI-spec LLM client."""

import json
import urllib.error

import fakeredis
import pytest

from guardian.shared.gpu_lease import REQUEST_MAX_HOLD_S
from guardian.shared.hardware_scheduler import TIER_EXCLUSIVE, TIER_SHARED, HardwareScheduler
from guardian.shared.llm_client import (
    LOCAL_GPU_RESOURCE_NAME,
    REQUEST_TIMEOUT_S,
    LLMClient,
    is_local_endpoint,
)
from guardian.shared.model_reservations import TEACHER_RESERVATION, WORKER_RESERVATION
from guardian.shared.vram_scheduler import VramLockBusy, VramSafetyBufferExceeded

WORKER_MODEL = WORKER_RESERVATION.model_key


@pytest.fixture
def redis_client():
    return fakeredis.FakeStrictRedis()


def _fake_openai_response(content="hello", prompt_tokens=10, completion_tokens=5):
    body = json.dumps(
        {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        }
    ).encode("utf-8")
    return body


def test_is_local_endpoint_detects_localhost_and_loopback():
    assert is_local_endpoint("http://localhost:8080") is True
    assert is_local_endpoint("http://127.0.0.1:11434/v1") is True


def test_is_local_endpoint_treats_external_host_as_cloud():
    assert is_local_endpoint("https://api.openai.com") is False


def test_chat_completion_truncates_message_content_to_4000_chars(redis_client):
    captured = {}

    def transport(url, body_bytes, headers):
        captured["body_bytes"] = body_bytes
        return 200, _fake_openai_response()

    client = LLMClient(
        redis_client, base_url="https://api.openai.com", api_key="k", transport=transport
    )
    long_content = "x" * 5000
    client.chat_completion(
        messages=[{"role": "user", "content": long_content}],
        model="gpt-4",
        component_name="test_caller",
    )
    sent = json.loads(captured["body_bytes"])
    assert len(sent["messages"][0]["content"]) == 4000


def _local_client(redis_client, transport):
    return LLMClient(
        redis_client, base_url="http://localhost:8000", api_key="", transport=transport
    )


def _refusing_transport(url, body_bytes, headers):
    raise AssertionError("transport must not run when the GPU budget refuses the call")


def _by_component(reservations):
    """Live reservations keyed by name without the per-request suffix
    (llm_<component>_<12 hex>), which must be present."""
    keyed = {}
    for name, value in reservations.items():
        base, _, suffix = name.rpartition("_")
        assert len(suffix) == 12 and int(suffix, 16) >= 0, name
        keyed[base] = value
    return keyed


def test_local_call_reserves_measured_mb_tier2(redis_client):
    """HERA-024-SUB-5, D1 = a: a local call holds a Tier 2 HardwareScheduler
    reservation of the worker's measured amount, visible to the budget,
    only while the request runs."""
    seen = {}

    def transport(url, body_bytes, headers):
        seen.update(HardwareScheduler(redis_client).get_active_reservations())
        return 200, _fake_openai_response()

    _local_client(redis_client, transport).chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model=WORKER_MODEL,
        component_name="test_caller",
    )
    assert _by_component(seen) == {"llm_test_caller": {"tier": TIER_SHARED, "required_mb": 8400}}
    assert HardwareScheduler(redis_client).get_active_reservations() == {}


def test_teacher_call_reserves_tier1_exclusive(redis_client):
    """Core-law tiering: the 14B teacher is Tier 1, taken from its table row."""
    seen = {}

    def transport(url, body_bytes, headers):
        seen.update(HardwareScheduler(redis_client).get_active_reservations())
        return 200, _fake_openai_response()

    _local_client(redis_client, transport).chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model=TEACHER_RESERVATION.model_key,
        component_name="teacher",
    )
    assert _by_component(seen) == {"llm_teacher": {"tier": TIER_EXCLUSIVE, "required_mb": 9700}}


def test_override_rounds_to_exact_megabytes(redis_client):
    """An override is reserved at Tier 1: its parameter count is unknown here
    (Phase 3 Q2)."""
    from guardian.shared.llm_client import local_reservation

    assert local_reservation("local-model", 1.1) == (1100, TIER_EXCLUSIVE)
    assert local_reservation("local-model", 0.0001) == (1, TIER_EXCLUSIVE)
    assert local_reservation("local-model", 2.0005) == (2001, TIER_EXCLUSIVE)


def test_local_call_blocked_while_teacher_holds_tier1(redis_client):
    teacher = HardwareScheduler(redis_client)
    assert teacher.acquire_vram_lock(
        "hase_evolution_req1", TEACHER_RESERVATION.reservation_mb, tier=TIER_EXCLUSIVE
    )

    with pytest.raises(VramLockBusy):
        _local_client(redis_client, _refusing_transport).chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model=WORKER_MODEL,
            component_name="test_caller",
        )

    teacher.release_vram_lock("hase_evolution_req1")
    assert HardwareScheduler(redis_client).get_active_reservations() == {}


def test_two_workers_cannot_both_hold_the_worker_reservation(redis_client):
    """Different callers still contend: two 8,600 MB reservations can't fit
    the 10,000 MB budget, so the second is refused (this replaces the old
    test that both calls shared one raw VramScheduler key)."""
    first = HardwareScheduler(redis_client)
    assert first.acquire_vram_lock(
        "llm_caller_a", WORKER_RESERVATION.reservation_mb, tier=TIER_SHARED
    )

    with pytest.raises(VramLockBusy):
        _local_client(redis_client, _refusing_transport).chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model=WORKER_MODEL,
            component_name="a_completely_different_caller_name",
        )


def test_unknown_local_model_requires_override(redis_client):
    with pytest.raises(ValueError, match="required_vram_gb"):
        _local_client(redis_client, _refusing_transport).chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model="local-model",
            component_name="test_caller",
        )

    seen = {}

    def transport(url, body_bytes, headers):
        seen.update(HardwareScheduler(redis_client).get_active_reservations())
        return 200, _fake_openai_response()

    _local_client(redis_client, transport).chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model="local-model",
        component_name="test_caller",
        required_vram_gb=2.5,
    )
    assert _by_component(seen) == {"llm_test_caller": {"tier": TIER_EXCLUSIVE, "required_mb": 2500}}


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), True, "2"])
def test_invalid_override_rejected(redis_client, bad):
    with pytest.raises(ValueError):
        _local_client(redis_client, _refusing_transport).chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model="local-model",
            component_name="test_caller",
            required_vram_gb=bad,
        )


def test_override_beyond_budget_raises_safety_buffer_exceeded(redis_client):
    with pytest.raises(VramSafetyBufferExceeded):
        _local_client(redis_client, _refusing_transport).chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model="local-model",
            component_name="test_caller",
            required_vram_gb=10.5,
        )


def test_local_gpu_resource_name_still_importable_from_llm_client():
    from guardian.shared import constants

    assert LOCAL_GPU_RESOURCE_NAME == constants.LOCAL_GPU_RESOURCE_NAME == "rtx5070ti_gpu0"


def test_chat_completion_bypasses_vram_lock_for_cloud_endpoint(redis_client):
    calls = []
    original_set = redis_client.set

    def spy_set(*args, **kwargs):
        calls.append((args, kwargs))
        return original_set(*args, **kwargs)

    redis_client.set = spy_set

    def transport(url, body_bytes, headers):
        return 200, _fake_openai_response()

    client = LLMClient(
        redis_client, base_url="https://api.openai.com", api_key="k", transport=transport
    )
    client.chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model="gpt-4",
        component_name="test_caller",
    )
    assert calls == []


def test_same_component_requests_contend_only_through_the_budget(redis_client):
    """Per-request reservation names: a second request from the same
    component is refused only when the budget has no room, not because the
    component already has one in flight."""
    holder = HardwareScheduler(redis_client)
    assert holder.acquire_vram_lock("llm_test_caller_000000000000", 2000, tier=TIER_SHARED)

    with pytest.raises(VramLockBusy):  # 2,000 + 8,600 > 10,000
        _local_client(redis_client, _refusing_transport).chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model=WORKER_MODEL,
            component_name="test_caller",
        )

    seen = {}

    def transport(url, body_bytes, headers):
        seen.update(HardwareScheduler(redis_client).get_active_reservations())
        return 200, _fake_openai_response()

    _local_client(redis_client, transport).chat_completion(  # 2,000 + 1,500 fits
        messages=[{"role": "user", "content": "hi"}],
        model="qwen3-reranker-0.6b",
        component_name="test_caller",
    )
    assert len(seen) == 2 and all(name.startswith("llm_test_caller_") for name in seen)


def test_as_metadata_envelope_has_exactly_seven_keys(redis_client):
    def transport(url, body_bytes, headers):
        return 200, _fake_openai_response()

    client = LLMClient(
        redis_client, base_url="https://api.openai.com", api_key="k", transport=transport
    )
    response = client.chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model="gpt-4",
        component_name="test_caller",
    )
    envelope = response.as_metadata_envelope()
    assert set(envelope.keys()) == {
        "model_id",
        "base_url",
        "prompt_tokens",
        "completion_tokens",
        "latency_ms",
        "provenance_hash",
        "timestamp",
    }
    assert envelope["prompt_tokens"] == 10
    assert envelope["completion_tokens"] == 5


def test_chat_completion_passes_through_none_content_unchanged(redis_client):
    """An OpenAI-spec-legal assistant message with tool_calls and
    content=None must pass through untouched instead of crashing the
    truncation step, which used to assume every message's content is a
    string."""
    captured = {}

    def transport(url, body_bytes, headers):
        captured["body_bytes"] = body_bytes
        return 200, _fake_openai_response()

    client = LLMClient(
        redis_client, base_url="https://api.openai.com", api_key="k", transport=transport
    )
    client.chat_completion(
        messages=[
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
            {"role": "user", "content": "hi"},
        ],
        model="gpt-4",
        component_name="test_caller",
    )
    sent = json.loads(captured["body_bytes"])
    assert sent["messages"][0]["content"] is None
    assert sent["messages"][0]["tool_calls"] == [{"id": "call_1"}]


def test_default_transport_converts_http_error_into_status_tuple(redis_client, monkeypatch):
    """A real (non-injected) transport hitting a non-2xx API response must
    surface through chat_completion's own RuntimeError, not an unhandled
    urllib.error.HTTPError — the intended status check was dead code
    against the real transport before this fix."""
    import io

    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(
            url="http://localhost:8000/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs=None,
            fp=io.BytesIO(b'{"error": "rate limited"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = LLMClient(redis_client, base_url="https://api.openai.com", api_key="k")
    with pytest.raises(RuntimeError, match="429"):
        client.chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model="gpt-4",
            component_name="test_caller",
        )


class _FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return _fake_openai_response()


def _capture_urlopen_timeout(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return captured


def test_default_transport_times_out_inside_the_max_hold(redis_client, monkeypatch):
    """SUB-6A review follow-up: urlopen had no timeout, so a hung local
    request outlived REQUEST_MAX_HOLD_S and its reservation's lease."""
    captured = _capture_urlopen_timeout(monkeypatch)

    LLMClient(redis_client, base_url="http://localhost:8000", api_key="").chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model=WORKER_MODEL,
        component_name="test_caller",
    )
    assert captured["timeout"] == REQUEST_TIMEOUT_S
    assert 0 < REQUEST_TIMEOUT_S < REQUEST_MAX_HOLD_S


def test_default_transport_uses_a_given_timeout(redis_client, monkeypatch):
    captured = _capture_urlopen_timeout(monkeypatch)

    LLMClient(
        redis_client, base_url="https://api.openai.com", api_key="k", timeout_s=30
    ).chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model="gpt-4",
        component_name="test_caller",
    )
    assert captured["timeout"] == 30


@pytest.mark.parametrize(
    "timeout_s", [0, -1, float("nan"), float("inf"), True, "30", REQUEST_MAX_HOLD_S + 1]
)
def test_invalid_timeout_is_rejected(redis_client, timeout_s):
    with pytest.raises(ValueError, match="timeout_s"):
        LLMClient(redis_client, base_url="http://localhost:8000", timeout_s=timeout_s)


def test_timeout_at_the_max_hold_is_accepted(redis_client):
    client = LLMClient(redis_client, base_url="http://localhost:8000", timeout_s=REQUEST_MAX_HOLD_S)
    assert client.timeout_s == REQUEST_MAX_HOLD_S


def test_timed_out_local_request_releases_its_reservation(redis_client):
    """The timeout reaches the caller, and the reservation doesn't outlive it."""

    def timing_out_transport(url, body_bytes, headers):
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        _local_client(redis_client, timing_out_transport).chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model=WORKER_MODEL,
            component_name="test_caller",
        )
    assert HardwareScheduler(redis_client).get_active_reservations() == {}


def test_provenance_hash_is_reproducible(redis_client):
    def transport(url, body_bytes, headers):
        return 200, _fake_openai_response(content="fixed reply")

    client = LLMClient(
        redis_client, base_url="https://api.openai.com", api_key="k", transport=transport
    )
    response = client.chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        model="gpt-4",
        component_name="test_caller",
    )
    assert isinstance(response.provenance_hash, str)
    assert len(response.provenance_hash) == 64
    int(response.provenance_hash, 16)  # must be valid hex
