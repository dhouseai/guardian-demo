# component: shared_mimo_hub
# role: model_identity_contract
# consumes: guardian/shared/model_fit/fit_estimate.py
# produces: ModelIdentity, ServingConfig, RuntimeIdentity, normalize_sha256
# db_role: none

"""The minimum model-identity contract (Phase 3 Q3/D-10, step S3).

A model's identity is its weights: weights_sha256, the SHA-256 of the whole
GGUF file. Two models are the same model iff their weights_sha256 is equal.
A model_key is HERA's label for looking a model up, a gguf_path is where its
file is, and neither is identity: two keys naming the same file are one
model. Nothing else (tier, budget, reservation, fit record, GPU, driver,
runtime or serving configuration) is part of it.

Three layers stay apart from identity:
- ServingConfig: how a model is served (context_length, kv_cache_type, mode).
  The same deployment is the same identity with the same ServingConfig.
- RuntimeIdentity: what serves it (runtime, the running runtime_version and
  runtime_flavour), as the host knows them; an unknown part is None.
- Execution provenance (S7) records these per execution, with role, keys
  and weights_basis; it isn't built here.

The host configuration and the fit registry spell the hash gguf_sha256.
That name is kept, and means exactly weights_sha256: HostedModel.gguf_sha256
is the model's declared weights_sha256 (HostedModel.identity), and a
FitKey's gguf_sha256 is the same hash. This module never reads or hashes a
file; checking the declared hash against the file at load is S6.
"""

import re
from dataclasses import dataclass
from typing import Optional

from guardian.shared.model_fit.fit_estimate import KV_ELEMENT_BYTES, MODES

_SHA256 = re.compile(r"[0-9a-f]{64}")


def normalize_sha256(value, what: str = "weights_sha256") -> str:
    """value as 64 lowercase hex digits (hex case carries no meaning), or
    ValueError naming what for anything else, empty or missing included."""
    normal = value.lower() if isinstance(value, str) else value
    if not isinstance(normal, str) or not _SHA256.fullmatch(normal):
        raise ValueError(f"{what} must be a SHA-256 of 64 hex digits, got {value!r}")
    return normal


@dataclass(frozen=True)
class ModelIdentity:
    """What a model is: its weights. Equal iff weights_sha256 is equal."""

    weights_sha256: str

    def __post_init__(self):
        object.__setattr__(self, "weights_sha256", normalize_sha256(self.weights_sha256))


@dataclass(frozen=True)
class ServingConfig:
    """How a model is served. Not identity: the same weights at another
    context length or KV type are the same model, served differently."""

    context_length: int
    kv_cache_type: str
    mode: str

    def __post_init__(self):
        ctx = self.context_length
        if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 1:
            raise ValueError(f"context_length must be a positive int, got {ctx!r}")
        if self.kv_cache_type not in KV_ELEMENT_BYTES or self.mode not in MODES:
            raise ValueError(f"invalid kv_cache_type {self.kv_cache_type!r} or mode {self.mode!r}")


@dataclass(frozen=True)
class RuntimeIdentity:
    """What serves a model. Not identity. runtime_version is the build the
    running binary reports, and None (like runtime_flavour) when unknown.
    runtime_artifact_sha256 (Phase 4 P4-S6, additive) is the SHA-256 of the
    executable the serving process actually runs, measured from that
    process (by the model host's server half); None when it wasn't measured."""

    runtime: str
    runtime_version: Optional[str] = None
    runtime_flavour: Optional[str] = None
    runtime_artifact_sha256: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.runtime, str) or not self.runtime:
            raise ValueError(f"runtime must be a non-empty string, got {self.runtime!r}")
        for name in ("runtime_version", "runtime_flavour"):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, str) and value):
                raise ValueError(f"{name} must be a non-empty string or None, got {value!r}")
        if self.runtime_artifact_sha256 is not None:
            digest = normalize_sha256(self.runtime_artifact_sha256, "runtime_artifact_sha256")
            object.__setattr__(self, "runtime_artifact_sha256", digest)
