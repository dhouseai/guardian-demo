"""Unit tests for the ATDP (Agent Trajectory Data Protocol) logger."""

import json
import threading

import pytest

from guardian.shared.atdp_logger import ATDPStep, ATDPTrajectoryLogger


class TestATDPStep:
    def test_truncates_long_observation_to_4000_chars(self):
        step = ATDPStep(
            observation="x" * 5000,
            hidden_state={},
            action={"tool": "noop"},
            outcome="ok",
            reward=0.0,
            metadata={},
            step_id=0,
        )
        assert len(step.observation) == 4000

    def test_does_not_truncate_observation_at_exactly_4000_chars(self):
        step = ATDPStep(
            observation="x" * 4000,
            hidden_state={},
            action={"tool": "noop"},
            outcome="ok",
            reward=0.0,
            metadata={},
            step_id=0,
        )
        assert len(step.observation) == 4000
        assert step.observation == "x" * 4000

    def test_rejects_reward_above_upper_bound(self):
        with pytest.raises(ValueError):
            ATDPStep(
                observation="obs",
                hidden_state={},
                action={},
                outcome="ok",
                reward=1.5,
                metadata={},
                step_id=0,
            )

    def test_rejects_reward_below_lower_bound(self):
        with pytest.raises(ValueError):
            ATDPStep(
                observation="obs",
                hidden_state={},
                action={},
                outcome="ok",
                reward=-1.5,
                metadata={},
                step_id=0,
            )

    def test_accepts_reward_at_inclusive_boundaries(self):
        ATDPStep(
            observation="obs",
            hidden_state={},
            action={},
            outcome="ok",
            reward=1.0,
            metadata={},
            step_id=0,
        )
        ATDPStep(
            observation="obs",
            hidden_state={},
            action={},
            outcome="ok",
            reward=-1.0,
            metadata={},
            step_id=0,
        )

    def test_to_dict_returns_exactly_seven_keys(self):
        step = ATDPStep(
            observation="obs",
            hidden_state={"plan": "search"},
            action={"tool": "text_search", "args": {"q": "x"}},
            outcome={"status": "ok"},
            reward=0.5,
            metadata={"model_id": "gpt-4"},
            step_id=3,
        )
        d = step.to_dict()
        assert set(d.keys()) == {
            "step_id",
            "observation",
            "hidden_state",
            "action",
            "outcome",
            "reward",
            "metadata",
        }
        assert d["step_id"] == 3
        assert d["reward"] == 0.5
        assert d["metadata"] == {"model_id": "gpt-4"}


class TestATDPTrajectoryLogger:
    def test_log_step_returns_sequential_step_ids(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-1", tenant_id="tenant-a", storage_dir=tmp_path
        )
        id0 = trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {})
        id1 = trajectory_logger.log_step("obs1", {}, {}, "ok", 0.0, {})
        id2 = trajectory_logger.log_step("obs2", {}, {}, "ok", 0.0, {})
        assert (id0, id1, id2) == (0, 1, 2)

    def test_log_step_persists_valid_json_with_matching_step_count(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-2", tenant_id="tenant-a", storage_dir=tmp_path
        )
        trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {})
        trajectory_logger.log_step("obs1", {}, {}, "ok", 0.0, {})

        storage_file = tmp_path / "sess-2.json"
        assert storage_file.exists()
        with open(storage_file) as f:
            data = json.load(f)
        assert data["step_count"] == 2
        assert len(data["steps"]) == 2

    def test_log_step_leaves_no_tmp_file_behind(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-3", tenant_id="tenant-a", storage_dir=tmp_path
        )
        trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {})
        # _persist_atomic uses a randomized-per-write tmp filename (see
        # its docstring comment), so this checks for any leftover *.tmp
        # rather than one fixed name.
        assert not any(tmp_path.glob("*.tmp"))

    def test_log_step_injects_session_and_tenant_metadata(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-4", tenant_id="tenant-b", storage_dir=tmp_path
        )
        trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {"model_id": "gpt-4"})
        storage_file = tmp_path / "sess-4.json"
        with open(storage_file) as f:
            data = json.load(f)
        step_metadata = data["steps"][0]["metadata"]
        assert step_metadata["session_id"] == "sess-4"
        assert step_metadata["tenant_id"] == "tenant-b"
        assert step_metadata["model_id"] == "gpt-4"

    def test_concurrent_log_step_calls_produce_valid_uncorrupted_json(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-5", tenant_id="tenant-a", storage_dir=tmp_path
        )

        def worker(i):
            trajectory_logger.log_step(f"obs{i}", {}, {}, "ok", 0.0, {})

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        storage_file = tmp_path / "sess-5.json"
        with open(storage_file) as f:
            data = json.load(f)
        assert data["step_count"] == 20
        assert len(data["steps"]) == 20
        step_ids = sorted(s["step_id"] for s in data["steps"])
        assert step_ids == list(range(20))


class TestConcurrentInstancesDoNotRaceTmpFiles:
    def test_two_independent_logger_instances_never_crash_on_same_session(self, tmp_path):
        """Reproduces the scenario a fixed tmp filename allowed: two
        ATDPTrajectoryLogger objects (not sharing an in-process lock,
        unlike query_pipeline.py's callers) both writing to the same
        session file concurrently. Before the randomized-tmp-name fix,
        one instance's os.replace() could race away the tmp file the
        other was still writing, crashing it with FileNotFoundError."""
        logger_a = ATDPTrajectoryLogger(
            session_id="sess-race", tenant_id="tenant-a", storage_dir=tmp_path
        )
        logger_b = ATDPTrajectoryLogger(
            session_id="sess-race", tenant_id="tenant-a", storage_dir=tmp_path
        )
        errors = []

        def worker(trajectory_logger, tag):
            try:
                for i in range(25):
                    trajectory_logger.log_step(f"{tag}{i}", {}, {}, "ok", 0.0, {})
            except Exception as exc:  # noqa: BLE001 — captured for the assertion below
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=(logger_a, "a"))
        t2 = threading.Thread(target=worker, args=(logger_b, "b"))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert errors == []
        with open(tmp_path / "sess-race.json") as f:
            json.load(f)  # must be valid, uncorrupted JSON
        assert not any(tmp_path.glob("*.tmp"))


class TestGetStep:
    def test_returns_persisted_shape_dict(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-20", tenant_id="tenant-a", storage_dir=tmp_path
        )
        step_id = trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {})
        step_dict = trajectory_logger.get_step(step_id)
        assert step_dict["step_id"] == step_id
        assert step_dict["observation"] == "obs0"


class TestReopenExistingSession:
    def test_reopening_loads_prior_steps_and_continues_numbering(self, tmp_path):
        first_logger = ATDPTrajectoryLogger(
            session_id="sess-21", tenant_id="tenant-a", storage_dir=tmp_path
        )
        first_logger.log_step("obs0", {}, {}, "ok", 0.0, {})
        first_logger.log_step("obs1", {}, {}, "ok", 0.0, {})

        reopened_logger = ATDPTrajectoryLogger(
            session_id="sess-21", tenant_id="tenant-a", storage_dir=tmp_path
        )
        new_step_id = reopened_logger.log_step("obs2", {}, {}, "ok", 0.0, {})
        assert new_step_id == 2

        with open(tmp_path / "sess-21.json") as f:
            data = json.load(f)
        assert data["step_count"] == 3

    def test_fresh_session_with_no_file_still_starts_empty(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-22", tenant_id="tenant-a", storage_dir=tmp_path
        )
        assert trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {}) == 0

    def test_update_late_bound_reward_works_after_reopening_session(self, tmp_path):
        first_logger = ATDPTrajectoryLogger(
            session_id="sess-23", tenant_id="tenant-a", storage_dir=tmp_path
        )
        step_id = first_logger.log_step("obs0", {}, {}, "ok", 0.0, {})

        reopened_logger = ATDPTrajectoryLogger(
            session_id="sess-23", tenant_id="tenant-a", storage_dir=tmp_path
        )
        result = reopened_logger.update_late_bound_reward(step_id, 0.7, critique="late critique")
        assert result is True

        with open(tmp_path / "sess-23.json") as f:
            data = json.load(f)
        assert data["steps"][0]["reward"] == 0.7
        assert data["steps"][0]["metadata"]["late_bound_critique"] == "late critique"
        assert data["steps"][0]["observation"] == "obs0"


class TestUpdateLateBoundReward:
    def test_updates_reward_and_preserves_causal_fields(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-10", tenant_id="tenant-a", storage_dir=tmp_path
        )
        step_id = trajectory_logger.log_step(
            "original obs", {"plan": "x"}, {"tool": "search"}, {"status": "ok"}, 0.0, {}
        )

        result = trajectory_logger.update_late_bound_reward(step_id, 0.9, critique="good call")
        assert result is True

        with open(tmp_path / "sess-10.json") as f:
            data = json.load(f)
        step = data["steps"][0]
        assert step["reward"] == 0.9
        assert step["metadata"]["late_bound_critique"] == "good call"
        assert step["observation"] == "original obs"
        assert step["hidden_state"] == {"plan": "x"}
        assert step["action"] == {"tool": "search"}
        assert step["outcome"] == {"status": "ok"}

    def test_returns_false_for_out_of_range_step_id(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-11", tenant_id="tenant-a", storage_dir=tmp_path
        )
        trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {})
        storage_file = tmp_path / "sess-11.json"
        mtime_before = storage_file.stat().st_mtime_ns

        result = trajectory_logger.update_late_bound_reward(999, 0.5)
        assert result is False
        assert storage_file.stat().st_mtime_ns == mtime_before

    def test_rejects_out_of_bound_reward(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-12", tenant_id="tenant-a", storage_dir=tmp_path
        )
        step_id = trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {})
        with pytest.raises(ValueError):
            trajectory_logger.update_late_bound_reward(step_id, 2.0)

    def test_update_without_critique_leaves_metadata_keys_otherwise_unchanged(self, tmp_path):
        trajectory_logger = ATDPTrajectoryLogger(
            session_id="sess-13", tenant_id="tenant-a", storage_dir=tmp_path
        )
        step_id = trajectory_logger.log_step("obs0", {}, {}, "ok", 0.0, {"model_id": "gpt-4"})
        trajectory_logger.update_late_bound_reward(step_id, 0.3)

        with open(tmp_path / "sess-13.json") as f:
            data = json.load(f)
        metadata = data["steps"][0]["metadata"]
        assert metadata["model_id"] == "gpt-4"
        assert "late_bound_critique" not in metadata
