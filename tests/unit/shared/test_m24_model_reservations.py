# component: m24_test_suite
# role: measured_vram_reservation_verification
# consumes: guardian/shared/model_reservations.py
# produces: pytest_m24_sub5_results
# db_role: none

"""HERA-024-SUB-5: the measured VRAM reservations table
(source: the SUB-4 inference-fit results, not in this repository)."""

import dataclasses

import pytest

from guardian.shared.hardware_scheduler import (
    TIER_EXCLUSIVE,
    USABLE_MB,
)
from guardian.shared.model_reservations import (
    MODEL_RESERVATIONS,
    TEACHER_RESERVATION,
    WORKER_RESERVATION,
    expected_reservation_mb,
    reservation_for,
    validate_reservation,
)


def test_table_matches_spike_measurements():
    teacher = TEACHER_RESERVATION
    assert (teacher.model_key, teacher.gguf_file) == (
        "qwen3-14b@q4_k_s",
        "unsloth/Qwen3-14B-GGUF/Qwen3-14B-Q4_K_S.gguf",
    )
    assert (teacher.context_length, teacher.kv_cache_type, teacher.runtime) == (
        8192,
        "q8_0",
        "llama-server",
    )
    assert (teacher.measured_mb, teacher.reservation_mb) == (9177, 9700)

    worker = WORKER_RESERVATION
    assert (worker.model_key, worker.gguf_file) == (
        "ornith-1.0-9b@q6_k",
        "ornith-ai/Ornith-1.0-9B-GGUF/ornith-1.0-9b-Q6_K.gguf",
    )
    assert (worker.context_length, worker.kv_cache_type, worker.runtime) == (
        32768,
        "f16",
        "llama-server",
    )
    assert (worker.measured_mb, worker.reservation_mb) == (7950, 8400)

    alternative = reservation_for("qwen3-14b@q3_k_m")
    assert (alternative.measured_mb, alternative.reservation_mb) == (8030, 8500)
    assert reservation_for("text-embedding-qwen3-embedding-0.6b").reservation_mb == 1500
    assert reservation_for("qwen3-reranker-0.6b").reservation_mb == 1500


def test_every_row_is_served_by_llama_server():
    """HERA-024-SUB-5-BUG-1-SUB-9 (D13): LM Studio is retired."""
    assert {row.runtime for row in MODEL_RESERVATIONS.values()} == {"llama-server"}
    with pytest.raises(ValueError, match="runtime"):
        validate_reservation(dataclasses.replace(TEACHER_RESERVATION, runtime="lmstudio"))


def test_every_reservation_within_budget_and_rule():
    assert len(MODEL_RESERVATIONS) == 5
    for key, row in MODEL_RESERVATIONS.items():
        assert key == row.model_key
        assert row.measured_mb <= row.reservation_mb <= USABLE_MB
        assert row.reservation_mb == expected_reservation_mb(row.measured_mb)
        assert row.source, f"{key} must cite its measurement"


def test_rule_rounds_up_to_100_mb_and_caps_at_budget():
    assert expected_reservation_mb(9179) == 9700
    assert expected_reservation_mb(8110) == 8600
    assert expected_reservation_mb(1000) == 1100  # exactly 1,050 rounds up
    assert expected_reservation_mb(9800) == USABLE_MB  # 10,290 capped


def test_teacher_rows_are_tier1_and_others_tier2():
    from guardian.shared.hardware_scheduler import TIER_SHARED

    tiers = {key: row.tier for key, row in MODEL_RESERVATIONS.items()}
    assert tiers == {
        "qwen3-14b@q4_k_s": TIER_EXCLUSIVE,
        "qwen3-14b@q3_k_m": TIER_EXCLUSIVE,
        "ornith-1.0-9b@q6_k": TIER_SHARED,
        "text-embedding-qwen3-embedding-0.6b": TIER_SHARED,
        "qwen3-reranker-0.6b": TIER_SHARED,
    }


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        reservation_for("nope")


@pytest.mark.parametrize(
    "change",
    [
        {"reservation_mb": 9000},  # below measured
        {"reservation_mb": 10100},  # above the usable budget
        {"reservation_mb": 9800},  # not the x1.05 round-up of 9,177
        {"measured_mb": 0},
        {"context_length": 0},
        {"source": ""},
    ],
)
def test_invalid_row_rejected_at_validation(change):
    with pytest.raises(ValueError):
        validate_reservation(dataclasses.replace(TEACHER_RESERVATION, **change))


def test_table_is_read_only():
    with pytest.raises(TypeError):
        MODEL_RESERVATIONS["x"] = TEACHER_RESERVATION  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        TEACHER_RESERVATION.reservation_mb = 1  # type: ignore[misc]
