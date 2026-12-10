# component: shared_mimo_hub
# role: measured_vram_reservations
# consumes: guardian/shared/hardware_scheduler.py, guardian/shared/model_fit/fit_estimate.py,
#           the SUB-4 inference-fit results (not in this repository)
# produces: ModelReservation, MODEL_RESERVATIONS, TEACHER_RESERVATION, WORKER_RESERVATION
# db_role: none

"""Measured VRAM reservations for HERA's local models (HERA-024-SUB-5).

Every number comes from the SUB-4 inference-fit spike on the laptop RTX 5070
Ti (its results aren't in this repository; MB = 10^6 bytes) and
is valid only for its exact configuration: model file, context length and
KV-cache type, as loaded by llama-server with --fit off and -np 1. The model
host (guardian/shared/model_host) launches each model with exactly its row's
settings; a different configuration needs a new measurement, not an edited
number.

The rule: reservation = measured x 1.05, rounded up to 100 MB, capped at
hardware_scheduler.USABLE_MB. Rows are checked at import. The cap isn't the
active budget (Phase 3 Q1: that's the per-machine one the model host
publishes); USABLE_MB is the fallback when none is published, and the cap
keeps every row admissible under that fallback.

HERA-024-SUB-5-BUG-1-SUB-9 (D13, llama.cpp everywhere) re-baselined every
row on llama-server and retired LM Studio: the worker drops from 8,600 to
8,400 MB and the embedder from 2,500 to 1,500. The model host holds a row's
reservation for as long as the model is loaded (HERA-024-SUB-6B).
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional

from guardian.shared.hardware_scheduler import TIER_EXCLUSIVE, TIER_SHARED, USABLE_MB
from guardian.shared.model_fit.fit_estimate import (  # noqa: F401  (re-exported)
    MARGIN_PERCENT,
    ROUND_TO_MB,
    reservation_mb,
)

_SOURCE = "SUB-4 inference-fit results"
KV_CACHE_TYPES = frozenset({"f16", "q8_0", "q4_0"})
RUNTIMES = frozenset({"llama-server"})
# The roles whose rows declare Tier 1 (exclusive). Under Phase 3 Q2 a role is
# only a declaration: the model host decides the effective tier from the
# file's parameter count (14B and up: exclusive) and this declaration.
EXCLUSIVE_ROLES = frozenset({"teacher", "teacher_alternative"})


@dataclass(frozen=True)
class ModelReservation:
    role: str
    model_key: str  # the id HERA sends as `model`
    gguf_file: str  # publisher/repository/file.gguf
    context_length: int
    kv_cache_type: str
    runtime: str
    measured_mb: int
    reservation_mb: int
    source: str

    @property
    def declared_tier(self) -> Optional[str]:
        """The tier this row declares (Phase 3 Q2): exclusive for the teacher
        roles, else none. A declaration can only raise a model's tier; the
        model host's effective_tier (its server half) is the authority."""
        return TIER_EXCLUSIVE if self.role in EXCLUSIVE_ROLES else None

    @property
    def tier(self) -> str:
        """The tier a client reserves this row at when the model host has
        published nothing for it (llm_client's table fallback)."""
        return self.declared_tier or TIER_SHARED


def expected_reservation_mb(measured_mb: int) -> int:
    """measured x 1.05, rounded up to ROUND_TO_MB (fit_estimate.reservation_mb,
    the rule's one implementation, shared with the fit check), capped at
    USABLE_MB (the fallback budget: the table-row import cap, Q1)."""
    return int(min(reservation_mb(measured_mb), USABLE_MB))


def validate_reservation(row: ModelReservation) -> None:
    """ValueError unless the row is complete and follows the rule."""
    for name in ("role", "model_key", "gguf_file", "source"):
        if not isinstance(getattr(row, name), str) or not getattr(row, name):
            raise ValueError(f"{name} must be a non-empty string")
    for name in ("context_length", "measured_mb", "reservation_mb"):
        value = getattr(row, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if row.kv_cache_type not in KV_CACHE_TYPES:
        raise ValueError(f"kv_cache_type must be one of {sorted(KV_CACHE_TYPES)}")
    if row.runtime not in RUNTIMES:
        raise ValueError(f"runtime must be one of {sorted(RUNTIMES)}")
    if not row.measured_mb <= row.reservation_mb <= USABLE_MB:
        raise ValueError(f"{row.model_key}: need measured <= reservation <= {USABLE_MB:g} MB")
    if row.reservation_mb != expected_reservation_mb(row.measured_mb):
        raise ValueError(f"{row.model_key}: reservation doesn't follow the x1.05 round-up rule")


_ROWS = (
    ModelReservation(
        role="teacher",
        model_key="qwen3-14b@q4_k_s",
        gguf_file="unsloth/Qwen3-14B-GGUF/Qwen3-14B-Q4_K_S.gguf",
        context_length=8192,
        kv_cache_type="q8_0",
        runtime="llama-server",
        measured_mb=9177,
        reservation_mb=9700,
        source=f"{_SOURCE} section 3.2 (llama-server; LM Studio measured 9,179, section 3.5)",
    ),
    ModelReservation(
        role="teacher_alternative",
        model_key="qwen3-14b@q3_k_m",
        gguf_file="unsloth/Qwen3-14B-GGUF/Qwen3-14B-Q3_K_M.gguf",
        context_length=8192,
        kv_cache_type="q8_0",
        runtime="llama-server",
        measured_mb=8030,
        reservation_mb=8500,
        source=f"{_SOURCE} section 3.2 (llama-server, run kvq8-20260928T220211)",
    ),
    ModelReservation(
        role="worker",
        model_key="ornith-1.0-9b@q6_k",
        gguf_file="ornith-ai/Ornith-1.0-9B-GGUF/ornith-1.0-9b-Q6_K.gguf",
        context_length=32768,
        kv_cache_type="f16",
        runtime="llama-server",
        measured_mb=7950,
        reservation_mb=8400,
        source=f"{_SOURCE} section 3.1, 32k row (llama-server; LM Studio measured 8,110)",
    ),
    ModelReservation(
        role="embedder",
        model_key="text-embedding-qwen3-embedding-0.6b",
        gguf_file="Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf",
        context_length=2048,
        kv_cache_type="f16",
        runtime="llama-server",
        measured_mb=1357,
        reservation_mb=1500,
        source=f"{_SOURCE} section 3.3, cell A1 (llama-server; LM Studio measured 2,302)",
    ),
    ModelReservation(
        role="reranker",
        model_key="qwen3-reranker-0.6b",
        gguf_file="ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf",
        context_length=2048,
        kv_cache_type="f16",
        runtime="llama-server",
        measured_mb=1357,
        reservation_mb=1500,
        source=f"{_SOURCE} section 3.3, cell A2",
    ),
)

for _row in _ROWS:
    validate_reservation(_row)
if len({row.model_key for row in _ROWS}) != len(_ROWS):
    raise ValueError("model_reservations: duplicate model_key")

MODEL_RESERVATIONS: Mapping[str, ModelReservation] = MappingProxyType(
    {row.model_key: row for row in _ROWS}
)
TEACHER_RESERVATION = MODEL_RESERVATIONS["qwen3-14b@q4_k_s"]
WORKER_RESERVATION = MODEL_RESERVATIONS["ornith-1.0-9b@q6_k"]


def reservation_for(model_key: str) -> ModelReservation:
    """The measured reservation for model_key. KeyError if it isn't measured."""
    return MODEL_RESERVATIONS[model_key]
