# component: m24_test_suite
# role: vram_fit_estimator_verification
# consumes: guardian/shared/model_fit/fit_estimate.py, guardian/shared/model_fit/catalogue.py,
#           tests/unit/shared/gguf_fixtures.py
# produces: pytest_m24_sub5_bug1_sub0_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SUB-0: the calibrated estimator and its catalogue.
D7: the estimate is within 10% of every measured llama-server cell."""

import dataclasses
import io
import json

import pytest

from guardian.shared.model_fit.catalogue import DEFAULT_PATH, load_catalogue
from guardian.shared.model_fit.fit_estimate import (
    CALIBRATED_UNCERTAINTY,
    LLAMA_SERVER_B11228,
    UNCALIBRATED_UNCERTAINTY,
    VERDICT_BORDERLINE,
    VERDICT_CLEARLY_FITS,
    VERDICT_CLEARLY_TOO_BIG,
    FitEstimate,
    ModelShape,
    classify,
    estimate,
    model_shape,
    reservation_mb,
)
from guardian.shared.model_fit.gguf_metadata import GgufError, read_gguf
from tests.unit.shared.gguf_fixtures import ARRAY, I32, gguf_bytes, meta, tensor

CATALOGUE = load_catalogue()


def cell_ids():
    return [f"{c.model_key}-{c.context_length}-{c.kv_cache_type}-{c.mode}" for c in CATALOGUE.cells]


@pytest.mark.parametrize("cell", CATALOGUE.cells, ids=cell_ids())
def test_d7_estimate_within_ten_percent_of_every_measured_cell(cell):
    shape = CATALOGUE.models[cell.model_key].shape
    fit = estimate(shape, cell.context_length, cell.kv_cache_type, cell.mode)
    assert abs(fit.point_mb - cell.measured_mb) <= 0.10 * cell.measured_mb
    # Regression guard: the calibrated architectures are far inside D7, and
    # every measurement lies inside the estimate's own range.
    assert abs(fit.point_mb - cell.measured_mb) <= 0.01 * cell.measured_mb
    assert fit.low_mb <= cell.measured_mb <= fit.high_mb
    assert fit.calibrated


def test_catalogue_covers_the_served_configurations():
    wanted = {
        ("ornith10-q6", 32768, "f16", "gen"),
        ("qwen3-14b-q4ks", 8192, "q8_0", "gen"),
        ("qwen3-14b-q3km", 8192, "q8_0", "gen"),
        ("embed-0.6b", 2048, "f16", "embed"),
        ("rerank-0.6b", 2048, "f16", "rerank"),
    }
    have = {(c.model_key, c.context_length, c.kv_cache_type, c.mode) for c in CATALOGUE.cells}
    assert wanted <= have
    assert CATALOGUE.environment["runtime"] == "llama-server"


def test_exact_match_needs_the_same_file_configuration_runtime_and_gpu():
    model = CATALOGUE.models["ornith10-q6"]
    env = CATALOGUE.environment
    args = ("f16", "gen", "llama-server", "b11228", env["gpu_name"])
    hit = CATALOGUE.exact_match(model.sha256, 32768, *args)
    assert hit is not None and hit.measured_mb == pytest.approx(7951.1)
    assert CATALOGUE.exact_match(model.sha256.upper(), 32768, *args) is not None
    assert CATALOGUE.exact_match(model.sha256, 12345, *args) is None
    assert CATALOGUE.exact_match("0" * 64, 32768, *args) is None
    other_gpu = args[:-1] + ("NVIDIA GeForce RTX 4090",)
    assert CATALOGUE.exact_match(model.sha256, 32768, *other_gpu) is None
    other_version = ("f16", "gen", "llama-server", "b9999", env["gpu_name"])
    assert CATALOGUE.exact_match(model.sha256, 32768, *other_version) is None


def test_catalogue_rejects_a_bad_hash_and_an_orphan_cell(tmp_path):
    raw = json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))
    bad_hash = json.loads(json.dumps(raw))
    bad_hash["models"]["ornith10-q6"]["sha256"] = "xyz"
    path = tmp_path / "c.json"
    path.write_text(json.dumps(bad_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_catalogue(path)
    orphan = json.loads(json.dumps(raw))
    orphan["cells"][0]["model"] = "nope"
    path.write_text(json.dumps(orphan), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown model"):
        load_catalogue(path)
    duplicate = json.loads(json.dumps(raw))
    duplicate["cells"].append(duplicate["cells"][0])
    path.write_text(json.dumps(duplicate), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_catalogue(path)


# ------------------------------------------------------------ model_shape from headers
def llama_like(extra=(), tensors=None, arch="qwen3", layers=2):
    entries = [
        meta("general.architecture", arch),
        meta(f"{arch}.block_count", layers),
        meta(f"{arch}.embedding_length", 64),
        meta(f"{arch}.feed_forward_length", 128),
        meta(f"{arch}.attention.head_count", 4),
        meta(f"{arch}.attention.head_count_kv", 2),
    ] + list(extra)
    if tensors is None:
        tensors = [
            tensor("token_embd.weight", (64, 100), 8),
            tensor("output.weight", (64, 100), 8),
            tensor("blk.0.attn_q.weight", (64, 64), 1),
            tensor("blk.1.attn_q.weight", (64, 64), 1),
        ]
    return read_gguf(io.BytesIO(gguf_bytes(entries, tensors)))


def test_shape_of_a_plain_transformer():
    shape = model_shape(llama_like())
    embd_bytes = 64 * 100 // 32 * 34
    assert shape.weights_cpu_bytes == embd_bytes
    assert shape.weights_gpu_bytes == embd_bytes + 2 * 64 * 64 * 2  # output + two layers
    # head_dim defaults to n_embd / n_head = 16; 2 layers x 2 heads x (16 + 16)
    assert shape.kv_elements_per_token == 2 * 2 * 32
    assert shape.max_k_width == 2 * 16
    assert shape.recurrent_state_floats == 0 and shape.notes == ()


def test_tied_embeddings_put_a_copy_of_token_embd_on_the_gpu():
    tensors = [tensor("token_embd.weight", (64, 100), 8), tensor("blk.0.x.weight", (64,), 0)]
    shape = model_shape(llama_like(tensors=tensors))
    embd_bytes = 64 * 100 // 32 * 34
    assert shape.weights_cpu_bytes == embd_bytes
    assert shape.weights_gpu_bytes == embd_bytes + 64 * 4


def test_multi_token_prediction_layers_are_skipped():
    tensors = [
        tensor("token_embd.weight", (64, 100), 8),
        tensor("output.weight", (64, 100), 8),
        tensor("blk.0.attn_q.weight", (64,), 0),
        tensor("blk.2.attn_q.weight", (64, 64), 0),  # the MTP layer
    ]
    shape = model_shape(
        llama_like(extra=[meta("qwen3.nextn_predict_layers", 1)], tensors=tensors, layers=3)
    )
    assert shape.n_layer == 2
    assert shape.weights_gpu_bytes == 64 * 100 // 32 * 34 + 64 * 4


def test_hybrid_interval_caches_only_attention_layers_and_counts_recurrent_state():
    ssm = [
        meta("qwen35.full_attention_interval", 4),
        meta("qwen35.ssm.conv_kernel", 4),
        meta("qwen35.ssm.state_size", 8),
        meta("qwen35.ssm.group_count", 2),
        meta("qwen35.ssm.inner_size", 32),
        meta("qwen35.attention.key_length", 16),
        meta("qwen35.attention.value_length", 16),
    ]
    shape = model_shape(llama_like(extra=ssm, arch="qwen35", layers=8))
    assert shape.kv_elements_per_token == 2 * 2 * 32  # layers 3 and 7
    per_layer = 3 * (32 + 2 * 2 * 8) + 8 * 32
    assert shape.recurrent_state_floats == 6 * per_layer


def test_per_layer_kv_heads_with_zeros_mark_recurrent_layers():
    entries = [
        meta("general.architecture", "jamba"),
        meta("jamba.block_count", 3),
        meta("jamba.embedding_length", 64),
        meta("jamba.attention.head_count", 4),
        meta("jamba.attention.head_count_kv", (I32, [0, 2, 0]), ARRAY),
        meta("jamba.ssm.inner_size", 32),
        meta("jamba.ssm.state_size", 8),
        meta("jamba.ssm.conv_kernel", 4),
    ]
    shape = model_shape(read_gguf(io.BytesIO(gguf_bytes(entries, []))))
    assert shape.kv_elements_per_token == 2 * 32  # one attention layer, head_dim 16
    assert shape.recurrent_state_floats == 2 * (3 * 32 + 8 * 32)
    assert shape.n_ff == 4 * 64  # defaulted


def test_missing_required_keys_raise():
    info = read_gguf(io.BytesIO(gguf_bytes([meta("general.architecture", "x")], [])))
    with pytest.raises(GgufError):
        model_shape(info)


def test_mla_and_missing_ssm_metadata_are_noted_and_uncalibrated():
    shape = model_shape(llama_like(extra=[meta("qwen3.attention.kv_lora_rank", 16)]))
    assert any("MLA" in note for note in shape.notes)
    fit = estimate(shape, 4096)
    assert not fit.calibrated
    assert fit.high_mb == pytest.approx(fit.point_mb * (1 + UNCALIBRATED_UNCERTAINTY), abs=0.2)


# ------------------------------------------------------------ estimate and classify
ORNITH = CATALOGUE.models["ornith10-q6"].shape


def test_estimate_parts_add_up_and_the_range_is_symmetric():
    fit = estimate(ORNITH, 32768)
    parts = fit.weights_mb + fit.kv_mb + fit.recurrent_mb + fit.compute_mb + fit.overhead_mb
    assert fit.point_mb == pytest.approx(parts, abs=0.3)
    assert fit.kv_mb == pytest.approx(1073.7, abs=0.1)
    assert fit.recurrent_mb == pytest.approx(52.7, abs=0.1)
    assert fit.high_mb == pytest.approx(fit.point_mb * (1 + CALIBRATED_UNCERTAINTY), abs=0.2)
    assert fit.low_mb == pytest.approx(fit.point_mb * (1 - CALIBRATED_UNCERTAINTY), abs=0.2)


def test_context_is_padded_to_256():
    assert estimate(ORNITH, 32768 - 255).kv_mb == estimate(ORNITH, 32768).kv_mb


def test_uncalibrated_architecture_gets_the_wide_range():
    shape = dataclasses.replace(ORNITH, architecture="llama")
    fit = estimate(shape, 32768)
    assert not fit.calibrated and "isn't calibrated" in fit.notes[0]
    assert fit.high_mb == pytest.approx(fit.point_mb * (1 + UNCALIBRATED_UNCERTAINTY), abs=0.2)


def test_sliding_window_lowers_only_the_low_end():
    windowed = dataclasses.replace(ORNITH, sliding_window=128)
    plain, fit = estimate(ORNITH, 32768), estimate(windowed, 32768)
    assert fit.point_mb == plain.point_mb and fit.high_mb == plain.high_mb
    assert fit.low_mb < plain.low_mb - 0.9 * plain.kv_mb
    assert any("sliding" in note for note in fit.notes)


def test_quantised_kv_adds_the_attention_copy_only_when_it_dominates():
    q14 = CATALOGUE.models["qwen3-14b-q4ks"].shape
    assert estimate(q14, 16384, "q8_0").compute_mb == estimate(q14, 16384, "f16").compute_mb
    assert estimate(q14, 32768, "q8_0").compute_mb > estimate(q14, 32768, "f16").compute_mb


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context_length": 0},
        {"context_length": True},
        {"context_length": 1024.0},
        {"context_length": 1024, "kv_cache_type": "q2_k"},
        {"context_length": 1024, "mode": "chat"},
    ],
)
def test_invalid_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        estimate(ORNITH, **kwargs)


@pytest.mark.parametrize(
    "measured, reserved", [(7950, 8400), (1357, 1500), (9177, 9700), (8030, 8500), (1000, 1100)]
)
def test_reservation_rule_matches_sub5(measured, reserved):
    assert reservation_mb(measured) == reserved


def _fit(low, high):
    return FitEstimate(
        0, 0, 0, 0, 0, low_mb=low, point_mb=(low + high) / 2, high_mb=high, calibrated=True
    )


@pytest.mark.parametrize(
    "low, high, verdict",
    [
        (8000, 9000, VERDICT_CLEARLY_FITS),  # reserves 9,500
        (8000, 9523, VERDICT_CLEARLY_FITS),  # reserves exactly the 10,000 budget
        (8000, 9524, VERDICT_BORDERLINE),  # reserves 10,100
        (10000, 10500, VERDICT_BORDERLINE),  # the low end exactly at the budget
        (10001, 10500, VERDICT_CLEARLY_TOO_BIG),
    ],
)
def test_classify(low, high, verdict):
    assert classify(_fit(low, high), 10000) == verdict


def test_classify_the_real_worker_and_teacher_against_ten_gb():
    q14 = CATALOGUE.models["qwen3-14b-q4km"].shape
    assert classify(estimate(ORNITH, 32768), 10000) == VERDICT_CLEARLY_FITS
    assert classify(estimate(q14, 8192, "q8_0"), 10000) == VERDICT_BORDERLINE
    assert classify(estimate(ORNITH, 262144), 10000) == VERDICT_CLEARLY_TOO_BIG


def test_default_profile_is_the_spike_build():
    assert LLAMA_SERVER_B11228.version == "b11228"
    assert isinstance(ORNITH, ModelShape)


def test_reservation_rule_has_one_implementation():
    """#10 (review, 2026-09-29): model_reservations uses fit_estimate's rule and
    only adds the budget cap, so the two can't drift apart."""
    from guardian.shared import model_reservations
    from guardian.shared.hardware_scheduler import USABLE_MB

    assert model_reservations.reservation_mb is reservation_mb
    for measured in range(1, 12_000, 7):
        expected = min(reservation_mb(measured), USABLE_MB)
        assert model_reservations.expected_reservation_mb(measured) == expected
    assert reservation_mb(1000) == reservation_mb(1000.0) == 1100  # 1,050 exactly: one step
    assert reservation_mb(8000) == 8400 and reservation_mb(8000.5) == 8500
