"""Milestone 7 Phase 3 — Backend API Contract Validation & SSE Stream
Protocol E2E Verification (section 5 of the master spec, which isn't in
this repository). Exercises the real POST /query/stream endpoint end to end:
API handshake/contract, SSE framing + ATDP trajectory persistence +
late-bound reward updates, and crash-resilience / VRAM mutex behavior.

These tests hit the real default trajectory storage path (query_api's
route doesn't expose a storage_dir override — deliberately, since a
production endpoint shouldn't take one from the caller) rather than an
isolated tmp_path, so every test uses a unique session_id and cleans up
its own trajectory files afterward: exactly the files named after the
session IDs HERA issued to this module's requests (F10b review #6), never
anything else in the shared anonymous directories.
"""

import json
import threading
import uuid
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

from guardian.query_api import service
from guardian.query_api.service import app
from guardian.shared.anonymous_session import ANONYMOUS_SESSION_HEADER
from guardian.shared.atdp_logger import ANONYMOUS_PREFIX, ATDPTrajectoryLogger
from guardian.shared.atdp_paths import (
    ANONYMOUS_DIRNAME,
    ANONYMOUS_TENANT_ID,
    anonymous_trajectory_dir,
)
from guardian.shared.hardware_scheduler import TIER_EXCLUSIVE, TIER_SHARED, HardwareScheduler
from guardian.shared.llm_client import LLMClient
from guardian.shared.model_reservations import WORKER_RESERVATION


class _RecordingClient(TestClient):
    """Records every anonymous session ID HERA issues to this module's
    requests (X-HERA-Session-Id), so each test removes only its own files."""

    def request(self, *args, **kwargs):
        response = super().request(*args, **kwargs)
        issued = response.headers.get(ANONYMOUS_SESSION_HEADER)
        if issued:
            _issued_ids.append(issued)
        return response


_issued_ids: list = []
client = _RecordingClient(app)

# Every request here is anonymous, so (P4-S5) each session's file is
# ANONYMOUS_PREFIX + its id and (P4-SEC F10b) it lives in the anonymous
# directory outside tenants/, whatever tenant_id the body names ("tenant-a").
TRAJECTORIES_DIR = anonymous_trajectory_dir()

# HERA-017-SUB-3: /query/stream also routes every step through
# AgenticDataProxy, which persists its own ATDP trajectory JSONL under
# this second, differently-shaped real path (same "no storage_dir
# override on a production endpoint" reasoning as TRAJECTORIES_DIR
# above — see module docstring). Every request in this file is anonymous,
# so (F10b) AnonymousDataProxy writes it outside tenants/ too.
DATA_PROXY_ANONYMOUS_DIR = (
    Path(__file__).resolve().parents[2] / "memory" / "long_term" / ANONYMOUS_DIRNAME
)


@pytest.fixture(autouse=True)
def reset_rate_limiter_between_tests():
    """query_api's rate-limit middleware applies to every route, not just
    /ingest, and _rate_windows is a module-level dict shared for the whole
    pytest process — same cross-test bleed
    tests/unit/query_api/conftest.py's fixture of the same name already
    guards against for that directory. This file's requests would
    otherwise start hitting 429s once the shared count crosses
    RATE_LIMIT_MAX, unrelated to anything this suite is actually testing."""
    service._rate_windows.clear()
    yield
    service._rate_windows.clear()


@pytest.fixture
def session_id():
    """A unique session_id per test to send. P4-SEC F10b #4: HERA issues
    an anonymous session's real ID (the X-HERA-Session-Id header) instead."""
    return f"e2e-{uuid.uuid4().hex}"


@pytest.fixture(autouse=True)
def remove_this_tests_anonymous_files():
    """After each test, removes the files named after the session IDs HERA
    issued to it, in ATDPTrajectoryLogger's anonymous path (TRAJECTORIES_DIR)
    and AgenticDataProxy's own JSONL path (DATA_PROXY_ANONYMOUS_DIR). Nothing
    else in those shared directories is listed or removed (F10b review #6),
    and the directories stay (F10b #9)."""
    _issued_ids.clear()
    yield
    _remove_owned(list(_issued_ids))
    _issued_ids.clear()


def _owned_paths(issued_ids) -> list:
    records = DATA_PROXY_ANONYMOUS_DIR / "trajectories"
    return [
        path
        for sid in issued_ids
        for path in (
            TRAJECTORIES_DIR / f"{ANONYMOUS_PREFIX}{sid}.json",
            records / f"trajectory_{sid}.jsonl",
        )
    ]


def _remove_owned(issued_ids) -> None:
    for path in _owned_paths(issued_ids):
        path.unlink(missing_ok=True)


def _sse_frames(raw_text: str) -> list:
    """Split raw text/event-stream text on the blank-line delimiter into
    frames of {field: value}. query_pipeline._format_sse emits W3C frames
    of `event: step`, `data: {...}` and `id: <event_id>` lines — the id is
    what lets an EventSource resume with Last-Event-ID."""
    frames = []
    for chunk in raw_text.split("\n\n"):
        if not chunk.strip():
            continue
        fields = {}
        for line in chunk.splitlines():
            name, sep, value = line.partition(": ")
            assert sep, f"SSE line is not `field: value`: {line!r}"
            fields[name] = value
        frames.append(fields)
    return frames


def _parse_sse_events(raw_text: str) -> list:
    """Each step frame's `data:` JSON payload."""
    events = []
    for frame in _sse_frames(raw_text):
        assert frame.get("event") == "step", f"not a step event: {frame!r}"
        assert "data" in frame, f"step event without data: {frame!r}"
        events.append(json.loads(frame["data"]))
    return events


# ---------------------------------------------------------------------
# 1. API Handshake & Contract Verification
# ---------------------------------------------------------------------


class TestApiHandshakeAndContract:
    def test_returns_200_and_event_stream_media_type(self, session_id):
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": "tenant-a", "session_id": session_id},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")

    def test_response_headers_are_non_buffering(self, session_id):
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": "tenant-a", "session_id": session_id},
        )
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["connection"] == "keep-alive"

    def test_rejects_payload_missing_required_fields(self):
        response = client.post("/query/stream", json={"tenant_id": "tenant-a", "session_id": "s"})
        assert response.status_code == 422  # no query

    def test_rejects_an_anonymous_payload_without_a_tenant_id(self):
        """P4-SEC F10b: session_id may be absent for an anonymous first turn,
        but tenant_id is still required (400, no session issued)."""
        response = client.post("/query/stream", json={"query": "relativity"})
        assert response.status_code == 400
        assert response.json()["detail"] == "tenant_id is required"
        assert ANONYMOUS_SESSION_HEADER not in response.headers

    def test_cleanup_removes_only_this_tests_own_files(self, session_id):
        """F10b review #6: a file another request creates in the shared
        anonymous directories during a test survives the test's cleanup."""
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": "tenant-a", "session_id": session_id},
        )
        issued = response.headers[ANONYMOUS_SESSION_HEADER]
        others = _owned_paths([f"unrelated-{uuid.uuid4().hex}"])
        for path in others:  # as a concurrent request's would, after this test began
            path.write_text("{}", encoding="utf-8")
        try:
            _remove_owned([issued])

            assert all(path.is_file() for path in others)
            assert not any(path.exists() for path in _owned_paths([issued]))
            assert TRAJECTORIES_DIR.is_dir()
        finally:
            for path in others:
                path.unlink(missing_ok=True)

    def test_truncates_query_exceeding_4000_chars_before_internal_pipeline(self, session_id):
        long_query = "x" * 5000
        response = client.post(
            "/query/stream",
            json={"query": long_query, "tenant_id": "tenant-a", "session_id": session_id},
        )
        assert response.status_code == 200
        events = _parse_sse_events(response.text)
        assert events[0]["action"]["args"]["query"] == "x" * 4000


# ---------------------------------------------------------------------
# 2. SSE Stream Protocol & ATDP Trajectory Verification
# ---------------------------------------------------------------------


class TestSseStreamAndAtdpTrajectory:
    def test_event_is_blank_line_delimited_w3c_frame(self, session_id):
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": "tenant-a", "session_id": session_id},
        )
        assert response.text.startswith("event: step\n")
        assert response.text.endswith("\n\n")
        for frame in _sse_frames(response.text):
            assert list(frame) == ["event", "data", "id"]
            json.loads(frame["data"])
            assert frame["id"]  # needed for Last-Event-ID resumption

    def test_step_event_contains_all_six_atdp_fields(self, session_id):
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": "tenant-a", "session_id": session_id},
        )
        step = _parse_sse_events(response.text)[0]
        # step_id plus the 6 formal ATDP fields (o_t, h_t, a_t, y_t, r_t, m_t)
        assert set(step.keys()) == {
            "step_id",
            "observation",
            "hidden_state",
            "action",
            "outcome",
            "reward",
            "metadata",
        }

    def test_late_bound_reward_update_persists_without_altering_causal_fields(self, session_id):
        response = client.post(
            "/query/stream",
            json={"query": "relativity", "tenant_id": "tenant-a", "session_id": session_id},
        )
        step = _parse_sse_events(response.text)[0]
        step_id = step["step_id"]
        issued = response.headers[ANONYMOUS_SESSION_HEADER]  # F10b #4: HERA's ID

        # Simulates an asynchronous critique arriving in a separate
        # request/process from the one that produced the SSE event above —
        # reopens the same on-disk session rather than reusing any
        # in-process object.
        reopened_logger = ATDPTrajectoryLogger(
            session_id=issued, tenant_id=ANONYMOUS_TENANT_ID, anonymous=True
        )
        result = reopened_logger.update_late_bound_reward(step_id, 0.6, critique="late critique")
        assert result is True

        with open(TRAJECTORIES_DIR / f"{ANONYMOUS_PREFIX}{issued}.json") as f:
            persisted = json.load(f)
        persisted_step = persisted["steps"][step_id]
        assert persisted_step["reward"] == 0.6
        assert persisted_step["metadata"]["late_bound_critique"] == "late critique"
        assert persisted_step["observation"] == step["observation"]
        assert persisted_step["action"] == step["action"]
        assert persisted_step["outcome"] == step["outcome"]


# ---------------------------------------------------------------------
# 3. E2E Crash-Resilience & Hardware Mutex Verification
# ---------------------------------------------------------------------


class TestCrashResilienceAndVramMutex:
    def test_concurrent_stream_requests_produce_valid_uncorrupted_trajectory(self, session_id):
        n_requests = 10
        responses = []
        # F10b #4: one first turn gets HERA's ID; the concurrent turns continue it.
        first = client.post(
            "/query/stream",
            json={"query": "physics", "tenant_id": "tenant-a", "session_id": session_id},
        )
        issued = first.headers[ANONYMOUS_SESSION_HEADER]

        def worker(index):
            responses.append(
                client.post(
                    "/query/stream",
                    json={"query": "physics", "tenant_id": "tenant-a", "session_id": issued},
                    headers={"x-client-id": f"e2e-{index}"},  # rate limit: 10/min per client
                )
            )

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_requests)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert [r.status_code for r in responses] == [200] * n_requests
        assert {r.headers[ANONYMOUS_SESSION_HEADER] for r in responses} == {issued}

        trajectory_file = TRAJECTORIES_DIR / f"{ANONYMOUS_PREFIX}{issued}.json"
        with open(trajectory_file) as f:
            data = json.load(f)  # raises if the file is partial/corrupted
        assert data["step_count"] == n_requests + 1
        assert not (TRAJECTORIES_DIR / f"{ANONYMOUS_PREFIX}{issued}.json.tmp").exists()

    def test_local_endpoint_acquires_and_releases_vram_lock(self):
        # HERA-024-SUB-5 (D1 = a): a local call holds a Tier 2
        # HardwareScheduler reservation sized from model_reservations,
        # not a bare lock on the GPU key.
        redis_client = fakeredis.FakeStrictRedis()
        held = {}

        def transport(url, body_bytes, headers):
            held.update(HardwareScheduler(redis_client).get_active_reservations())
            return 200, json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }
            ).encode("utf-8")

        llm_client = LLMClient(
            redis_client, base_url="http://localhost:11434", api_key="", transport=transport
        )
        llm_client.chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            model=WORKER_RESERVATION.model_key,
            component_name="e2e_worker",
        )
        [(name, reservation)] = held.items()  # per-request name: llm_e2e_worker_<hex>
        assert name.startswith("llm_e2e_worker_")
        assert reservation == {
            "tier": TIER_SHARED,
            "required_mb": WORKER_RESERVATION.reservation_mb,
        }
        assert HardwareScheduler(redis_client).get_active_reservations() == {}

    def test_cloud_endpoint_bypasses_vram_lock(self):
        redis_client = fakeredis.FakeStrictRedis()
        lock_calls = []
        original_set = redis_client.set
        redis_client.set = lambda *a, **kw: lock_calls.append((a, kw)) or original_set(*a, **kw)

        def transport(url, body_bytes, headers):
            return 200, json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }
            ).encode("utf-8")

        llm_client = LLMClient(
            redis_client, base_url="https://api.openai.com", api_key="k", transport=transport
        )
        llm_client.chat_completion(
            messages=[{"role": "user", "content": "hi"}], model="gpt-4", component_name="e2e_worker"
        )
        assert lock_calls == []

    def test_busy_vram_lock_blocks_a_second_local_caller(self):
        # An exclusive (Tier 1) holder of the GPU, as the teacher would be,
        # refuses the worker's Tier 2 reservation.
        redis_client = fakeredis.FakeStrictRedis()
        holder = HardwareScheduler(redis_client)
        assert holder.acquire_vram_lock("hase_evolution_holder", 9700, tier=TIER_EXCLUSIVE) is True

        def transport(url, body_bytes, headers):
            raise AssertionError("transport must not run while the lock is held")

        from guardian.shared.vram_scheduler import VramLockBusy

        llm_client = LLMClient(
            redis_client, base_url="http://localhost:11434", api_key="", transport=transport
        )
        with pytest.raises(VramLockBusy):
            llm_client.chat_completion(
                messages=[{"role": "user", "content": "hi"}],
                model=WORKER_RESERVATION.model_key,
                component_name="e2e_worker",
            )
