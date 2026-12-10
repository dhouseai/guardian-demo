# component: shared_mimo_hub
# role: vram_fit_estimator
# consumes: guardian/shared/model_fit/gguf_metadata.py
# produces: ModelShape, RuntimeProfile, FitEstimate, model_shape, estimate, classify
# db_role: none

"""Calibrated VRAM estimate for one model configuration (HERA-024-SUB-5-BUG-1-SUB-0).

The instant half of the fit check (D2): from GGUF metadata alone it predicts
what one llama-server process will hold on the GPU, as a range, and
classifies that against a machine's usable budget.

The model is the one the SUB-4 spike confirmed from llama-server's own
buffer log lines (Section 2 of its results, which aren't in this repository):

    process = GPU weights + KV cache + recurrent state + compute buffer + CUDA context

- GPU weights: every tensor except the input embeddings, which llama.cpp
  keeps in system RAM. A model with tied embeddings (no output.weight) gets
  a second copy of token_embd on the GPU as its output layer. Multi-token
  prediction layers (nextn_predict_layers) aren't loaded by default.
- KV cache: context (padded to 256) x the KV width of every attention layer
  x the cache type's bytes per element. Hybrid models (full_attention_interval,
  or per-layer KV head counts of 0) cache only their attention layers.
- Recurrent state: f32, per recurrent layer, (d_conv - 1) x (d_inner +
  2 x n_group x d_state) + d_state x d_inner.
- Compute buffer (generation): the larger of the feed-forward phase and, for
  a quantised KV cache, the attention phase's f16 copy of K and V, plus the
  f16 attention mask. Embedding and rerank servers run non-causal batches
  of up to 2,048 tokens, which the attention scores dominate.
- CUDA context: a per-runtime constant (about 185 MB for llama.cpp b11228,
  CUDA 13.4, on the RTX 5070 Ti Laptop).

Calibration (D7): within 1% of every cell in catalogue_llama_server.json (the
target is 10%). What the formula can't pin down (an uncalibrated architecture,
a sliding window with no layer pattern in the metadata) widens the range, so
the fit check measures instead of trusting it.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

from guardian.shared.model_fit.gguf_metadata import GgufError, GgufModelInfo

MB = 1_000_000
KV_ELEMENT_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}
MODES = frozenset({"gen", "embed", "rerank"})
CPU_INPUT_TENSORS = frozenset(
    {"token_embd.weight", "per_layer_token_embd.weight", "token_types.weight"}
)
RECURRENT_ONLY_ARCHITECTURES = frozenset({"mamba", "mamba2"})
NON_CAUSAL_MAX_UBATCH = 2048
MARGIN_PERCENT = 105  # the SUB-5 reservation rule: measured x 1.05 ...
ROUND_TO_MB = 100  # ... rounded up to 100 MB
# Half-widths of the estimate range, as a fraction of the point estimate.
CALIBRATED_UNCERTAINTY = 0.03
NON_CAUSAL_UNCERTAINTY = 0.05  # embed/rerank: calibrated on fewer cells
UNCALIBRATED_UNCERTAINTY = 0.10

VERDICT_CLEARLY_FITS = "clearly_fits"
VERDICT_BORDERLINE = "borderline"
VERDICT_CLEARLY_TOO_BIG = "clearly_too_big"


@dataclass(frozen=True)
class ModelShape:
    """What the estimate needs from a GGUF file. Stored in the catalogue, so
    calibration runs without the multi-GB files."""

    architecture: str
    n_layer: int  # excluding multi-token-prediction layers
    n_embd: int
    n_ff: int
    n_head: int
    kv_elements_per_token: int  # sum over attention layers of kv_heads x (k_len + v_len)
    max_k_width: int  # largest kv_heads x k_len of one layer
    recurrent_state_floats: int  # summed over recurrent layers
    weights_gpu_bytes: int
    weights_cpu_bytes: int
    sliding_window: Optional[int] = None
    notes: Tuple[str, ...] = ()  # why the layout is uncertain, if it is


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    version: str
    context_overhead_mb: float
    calibrated_architectures: frozenset
    n_ubatch: int = 512
    ctx_padding: int = 256


LLAMA_SERVER_B11228 = RuntimeProfile(
    name="llama-server",
    version="b11228",
    context_overhead_mb=185.0,
    calibrated_architectures=frozenset({"qwen3", "qwen35"}),
)


@dataclass(frozen=True)
class FitEstimate:
    weights_mb: float
    kv_mb: float
    recurrent_mb: float
    compute_mb: float
    overhead_mb: float
    low_mb: float
    point_mb: float
    high_mb: float
    calibrated: bool
    notes: Tuple[str, ...] = field(default=())


def _as_int(value, name: str, reduce=max) -> int:
    """An int, or a per-layer array reduced to one (max by default)."""
    if isinstance(value, list):
        if not value or not all(isinstance(v, int) for v in value):
            raise GgufError(f"{name} must be an int or a list of ints")
        value = reduce(value)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise GgufError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _per_layer(value, n_layer: int, name: str) -> Tuple[int, ...]:
    if isinstance(value, list):
        if len(value) < n_layer:
            raise GgufError(f"{name} has {len(value)} entries for {n_layer} layers")
        return tuple(_as_int(v, name) for v in value[:n_layer])
    return (_as_int(value, name),) * n_layer


def _is_recurrent(info: GgufModelInfo, n_layer: int, kv_heads: Tuple[int, ...]) -> Tuple[bool, ...]:
    interval = info.arch_value("full_attention_interval")
    if interval is not None:
        interval = _as_int(interval, "full_attention_interval")
        if interval < 1:
            raise GgufError("full_attention_interval must be at least 1")
        return tuple((i + 1) % interval != 0 for i in range(n_layer))
    if info.architecture in RECURRENT_ONLY_ARCHITECTURES:
        return (True,) * n_layer
    has_ssm = info.arch_value("ssm.inner_size") is not None
    return tuple(has_ssm and heads == 0 for heads in kv_heads)


def model_shape(info: GgufModelInfo) -> ModelShape:
    """The estimate's inputs from a parsed header. GgufError when a key the
    estimate can't do without is missing."""
    notes = []
    nextn = _as_int(info.arch_value("nextn_predict_layers", 0), "nextn_predict_layers")
    n_layer = _as_int(info.arch_value("block_count"), "block_count") - nextn
    n_embd = _as_int(info.arch_value("embedding_length"), "embedding_length")
    n_head = _as_int(info.arch_value("attention.head_count", 0), "attention.head_count")
    if n_layer < 1 or n_embd < 1:
        raise GgufError("block_count and embedding_length must be positive")
    n_ff = _as_int(info.arch_value("feed_forward_length", 4 * n_embd), "feed_forward_length")
    kv_heads = _per_layer(
        info.arch_value("attention.head_count_kv", n_head), n_layer, "head_count_kv"
    )
    default_head_dim = n_embd // n_head if n_head else 0
    k_len = _as_int(info.arch_value("attention.key_length", default_head_dim), "key_length")
    v_len = _as_int(info.arch_value("attention.value_length", default_head_dim), "value_length")
    recurrent = _is_recurrent(info, n_layer, kv_heads)

    kv_elements = sum(h * (k_len + v_len) for h, r in zip(kv_heads, recurrent) if not r)
    max_k_width = max((h * k_len for h, r in zip(kv_heads, recurrent) if not r), default=0)
    d_inner = _as_int(info.arch_value("ssm.inner_size", 0), "ssm.inner_size")
    d_state = _as_int(info.arch_value("ssm.state_size", 0), "ssm.state_size")
    d_conv = _as_int(info.arch_value("ssm.conv_kernel", 1), "ssm.conv_kernel")
    n_group = _as_int(info.arch_value("ssm.group_count", 0), "ssm.group_count")
    per_layer_state = max(d_conv - 1, 0) * (d_inner + 2 * n_group * d_state) + d_state * d_inner
    if any(recurrent) and per_layer_state == 0:
        notes.append("recurrent layers without ssm metadata; their state isn't estimated")
    if info.arch_value("attention.kv_lora_rank") is not None:
        notes.append("compressed (MLA) attention; the KV estimate is an upper bound")

    skipped = {f"blk.{i}." for i in range(n_layer, n_layer + nextn)}
    cpu = gpu = 0
    for tensor in info.tensors:
        if any(tensor.name.startswith(prefix) for prefix in skipped):
            continue
        if tensor.name in CPU_INPUT_TENSORS:
            cpu += tensor.n_bytes
        else:
            gpu += tensor.n_bytes
    embeddings = info.tensor("token_embd.weight")
    if info.tensor("output.weight") is None and embeddings is not None:
        gpu += embeddings.n_bytes  # tied embeddings: the output layer is a GPU copy

    window = info.arch_value("attention.sliding_window")
    return ModelShape(
        architecture=info.architecture,
        n_layer=n_layer,
        n_embd=n_embd,
        n_ff=n_ff,
        n_head=n_head,
        kv_elements_per_token=kv_elements,
        max_k_width=max_k_width,
        recurrent_state_floats=per_layer_state * sum(recurrent),
        weights_gpu_bytes=gpu,
        weights_cpu_bytes=cpu,
        sliding_window=_as_int(window, "sliding_window", min) if window else None,
        notes=tuple(notes),
    )


def _compute_bytes(shape: ModelShape, ctx: int, kv_type: str, mode: str, n_ubatch: int) -> float:
    if mode == "gen":
        ffn_phase = n_ubatch * 4 * 3 * (shape.n_ff + shape.n_embd)
        attn_phase = 4 * n_ubatch * shape.n_embd * 4
        if kv_type not in ("f16", "bf16", "f32"):
            attn_phase += 2 * ctx * shape.max_k_width * 2  # f16 copies of K and V
        return max(ffn_phase, attn_phase) + ctx * n_ubatch * 2
    ubatch = min(ctx, NON_CAUSAL_MAX_UBATCH)
    return shape.n_head * ctx * ubatch * 4 + 4 * ubatch * shape.n_embd * 4 + ctx * ubatch * 2


def estimate(
    shape: ModelShape,
    context_length: int,
    kv_cache_type: str = "f16",
    mode: str = "gen",
    profile: RuntimeProfile = LLAMA_SERVER_B11228,
) -> FitEstimate:
    """The range, in MB, one llama-server process for this configuration is
    expected to hold on the GPU (-np 1, all layers offloaded, --fit off)."""
    if (
        isinstance(context_length, bool)
        or not isinstance(context_length, int)
        or context_length < 1
    ):
        raise ValueError(f"context_length must be a positive int, got {context_length!r}")
    if kv_cache_type not in KV_ELEMENT_BYTES:
        raise ValueError(f"kv_cache_type must be one of {sorted(KV_ELEMENT_BYTES)}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    ctx = -(-context_length // profile.ctx_padding) * profile.ctx_padding
    kv_bytes = ctx * shape.kv_elements_per_token * KV_ELEMENT_BYTES[kv_cache_type]
    parts = {
        "weights_mb": shape.weights_gpu_bytes / MB,
        "kv_mb": kv_bytes / MB,
        "recurrent_mb": shape.recurrent_state_floats * 4 / MB,
        "compute_mb": _compute_bytes(shape, ctx, kv_cache_type, mode, profile.n_ubatch) / MB,
        "overhead_mb": profile.context_overhead_mb,
    }
    point = sum(parts.values())

    notes = list(shape.notes)
    calibrated = shape.architecture in profile.calibrated_architectures and not notes
    if not calibrated:
        notes.append(f"{shape.architecture} isn't calibrated for {profile.name} {profile.version}")
        spread = UNCALIBRATED_UNCERTAINTY
    else:
        spread = CALIBRATED_UNCERTAINTY if mode == "gen" else NON_CAUSAL_UNCERTAINTY
    low, high = point * (1 - spread), point * (1 + spread)
    if shape.sliding_window and shape.sliding_window < ctx:
        # The metadata doesn't say which layers slide; at best all of them do.
        windowed = min(ctx, shape.sliding_window + profile.n_ubatch) / ctx
        low -= parts["kv_mb"] * (1 - windowed)
        notes.append("sliding-window attention: the low end assumes every layer slides")
    return FitEstimate(
        **{k: round(v, 1) for k, v in parts.items()},
        low_mb=round(low, 1),
        point_mb=round(point, 1),
        high_mb=round(high, 1),
        calibrated=calibrated,
        notes=tuple(notes),
    )


def reservation_mb(measured_mb: float) -> int:
    """The SUB-5 rule's one implementation (model_reservations adds the cap):
    x1.05, rounded up to 100 MB; exact for ints, floats rounded to 6 places."""
    scaled = measured_mb * MARGIN_PERCENT
    scaled = scaled if isinstance(scaled, int) else round(scaled, 6)
    return int(-(-scaled // (ROUND_TO_MB * 100))) * ROUND_TO_MB  # exact ceiling


def classify(fit: FitEstimate, budget_mb: float) -> str:
    """clearly_too_big when even the low end exceeds the budget; clearly_fits
    when the high end's reservation fits it; borderline otherwise, which the
    fit check settles by measuring (D2)."""
    if fit.low_mb > budget_mb:
        return VERDICT_CLEARLY_TOO_BIG
    if reservation_mb(fit.high_mb) <= budget_mb:
        return VERDICT_CLEARLY_FITS
    return VERDICT_BORDERLINE
