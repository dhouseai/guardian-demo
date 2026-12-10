"""Unit tests for the SSE query-trajectory streaming pipeline
(guardian/shared/query_pipeline.py).

Drives the async generator via asyncio.run() from plain sync test
functions rather than pulling in pytest-asyncio/anyio test marks, matching
the rest of this repo (no async test-runner plugin is configured
anywhere else)."""

import asyncio
import json

import pytest
from pydantic import ValidationError

from guardian.shared.anonymous_session import new_anonymous_session_id
from guardian.shared.atdp_logger import ANONYMOUS_PREFIX, ATDPTrajectoryLogger
from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID
from guardian.shared.query_pipeline import QueryStreamRequest, stream_query_trajectory

# P4-SEC F10b: a direct anonymous turn runs only under an ID HERA issued.
SESS_1, SESS_2, SESS_3, SESS_4, SESS_REJECTED, SESS_SHARED = (
    new_anonymous_session_id() for _ in range(6)
)
SESS_PARALLEL = [new_anonymous_session_id() for _ in range(5)]


async def _collect_async(async_gen):
    return [chunk async for chunk in async_gen]


def _collect(async_gen):
    return asyncio.run(_collect_async(async_gen))


class TestQueryStreamRequest:
    def test_requires_query_tenant_id_and_session_id(self):
        request = QueryStreamRequest(query="q", tenant_id="t1", session_id="s1")
        assert request.query == "q"

    def test_missing_field_raises_validation_error(self):
        with pytest.raises(ValidationError):
            QueryStreamRequest(tenant_id="t1", session_id="s1")

    def test_session_id_may_be_absent_in_the_model(self):
        """P4-SEC F10b: an anonymous first turn has no session ID to send;
        a request with a token still needs one (resolve_stream_identity's 422)."""
        assert QueryStreamRequest(query="q", tenant_id="t1").session_id is None


class TestStreamQueryTrajectory:
    def test_yields_one_sse_framed_event(self, tmp_path):
        """HERA-019: SSE frames are now W3C-standard event/data/id lines
        (the `id:` line is what makes Last-Event-ID reconnection recovery
        possible at all), not just a bare `data: ` line."""
        chunks = _collect(
            stream_query_trajectory("relativity", "tenant-a", SESS_1, storage_dir=tmp_path)
        )
        assert len(chunks) == 1
        assert chunks[0].startswith("event: step\n")
        assert "\ndata: " in chunks[0]
        assert "\nid: 0\n" in chunks[0]
        assert chunks[0].endswith("\n\n")

    def test_event_payload_contains_all_seven_atdp_fields(self, tmp_path):
        chunks = _collect(
            stream_query_trajectory("relativity", "tenant-a", SESS_2, storage_dir=tmp_path)
        )
        data_line = next(line for line in chunks[0].splitlines() if line.startswith("data: "))
        payload = json.loads(data_line[len("data: ") :])
        assert set(payload.keys()) == {
            "step_id",
            "observation",
            "hidden_state",
            "action",
            "outcome",
            "reward",
            "metadata",
        }

    def test_truncates_query_over_4000_chars_before_logging(self, tmp_path):
        long_query = "x" * 5000
        _collect(stream_query_trajectory(long_query, "tenant-a", SESS_3, storage_dir=tmp_path))
        trajectory_logger = ATDPTrajectoryLogger(
            session_id=SESS_3,
            tenant_id=ANONYMOUS_TENANT_ID,  # F10b: the server's anonymous stamp
            storage_dir=tmp_path,
            anonymous=True,
        )
        step = trajectory_logger.get_step(0)
        assert step["action"]["args"]["query"] == "x" * 4000

    def test_persists_to_disk_at_session_file(self, tmp_path):
        _collect(stream_query_trajectory("relativity", "tenant-a", SESS_4, storage_dir=tmp_path))
        assert (tmp_path / f"{ANONYMOUS_PREFIX}{SESS_4}.json").exists()

    def test_concurrent_different_sessions_dont_cross_contaminate(self, tmp_path):
        """Regression guard for the fix from a single process-wide lock to
        per-session locks: unrelated sessions must not interfere with each
        other's step numbering or files."""

        async def run_all():
            return await asyncio.gather(
                *[
                    _collect_async(
                        stream_query_trajectory(
                            "relativity", "tenant-a", SESS_PARALLEL[i], storage_dir=tmp_path
                        )
                    )
                    for i in range(5)
                ]
            )

        asyncio.run(run_all())

        for i in range(5):
            with open(tmp_path / f"{ANONYMOUS_PREFIX}{SESS_PARALLEL[i]}.json") as f:
                data = json.load(f)
            assert data["step_count"] == 1

    def test_rejected_capability_leaves_nothing_persisted_by_either_logger(self, tmp_path):
        """Regression guard: the capability gate used to run only inside
        AgenticDataProxy.intercept_step, AFTER ATDPTrajectoryLogger had
        already committed the raw step to disk — so a "rejected" request
        still left the unauthorized action's unredacted data durably
        logged. The gate must now run before either logger writes
        anything, so a PermissionError must leave zero files behind."""
        with pytest.raises(PermissionError):
            asyncio.run(
                _collect_async(
                    stream_query_trajectory(
                        "relativity",
                        "tenant-a",
                        SESS_REJECTED,
                        storage_dir=tmp_path,
                        permitted_tools=["some_other_tool"],
                    )
                )
            )

        assert not (tmp_path / f"{ANONYMOUS_PREFIX}{SESS_REJECTED}.json").exists()
        # Neither logger left anything: no session file, no data-proxy record
        # (F10b: an anonymous one would be under memory/long_term/anonymous).
        assert [p for p in tmp_path.rglob("*") if p.is_file()] == []

    def test_concurrent_same_session_calls_still_serialize_correctly(self, tmp_path):
        """The per-session lock must still fully protect a single session
        against concurrent writers, same as the process-wide lock did."""

        async def run_all():
            return await asyncio.gather(
                *[
                    _collect_async(
                        stream_query_trajectory(
                            "relativity", "tenant-a", SESS_SHARED, storage_dir=tmp_path
                        )
                    )
                    for _ in range(10)
                ]
            )

        asyncio.run(run_all())

        with open(tmp_path / f"{ANONYMOUS_PREFIX}{SESS_SHARED}.json") as f:
            data = json.load(f)
        assert data["step_count"] == 10
