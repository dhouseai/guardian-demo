# component: shared_mimo_hub
# role: fit_calibration_catalogue
# consumes: guardian/shared/model_fit/catalogue_llama_server.json,
#           guardian/shared/model_fit/fit_estimate.py
# produces: Catalogue, CatalogueModel, CatalogueCell, load_catalogue
# db_role: read_only

"""The in-house measurements, as prior knowledge (HERA-024-SUB-5-BUG-1-SUB-0; spec Section 6).

catalogue_llama_server.json holds every configuration the SUB-4 spike measured
through llama-server on the laptop RTX 5070 Ti: the model's GGUF identity
(SHA-256 and size), its ModelShape, and the measured per-process VRAM. It's
the estimator's calibration set, and an exact match (same file hash, same
configuration, same runtime version and GPU) can let the fit check call an
estimate clearly_fits. It is never the verdict for anything borderline: the
client machine's own measurement stays the ground truth.

A build script outside this repository regenerates the file.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

from guardian.shared.model_fit.fit_estimate import KV_ELEMENT_BYTES, MODES, ModelShape

DEFAULT_PATH = Path(__file__).with_name("catalogue_llama_server.json")
SCHEMA_VERSION = 1
_ENVIRONMENT_KEYS = ("runtime", "runtime_version", "gpu_name", "gpu_total_mb", "driver", "os")


@dataclass(frozen=True)
class CatalogueModel:
    key: str
    gguf_file: str
    size_bytes: int
    sha256: str
    shape: ModelShape


@dataclass(frozen=True)
class CatalogueCell:
    model_key: str
    context_length: int
    kv_cache_type: str
    mode: str
    measured_mb: float
    run_id: str


@dataclass(frozen=True)
class Catalogue:
    environment: Mapping[str, object]
    models: Mapping[str, CatalogueModel]
    cells: Tuple[CatalogueCell, ...]

    def model_by_sha256(self, sha256: str) -> Optional[CatalogueModel]:
        return next((m for m in self.models.values() if m.sha256 == sha256.lower()), None)

    def exact_match(
        self,
        sha256: str,
        context_length: int,
        kv_cache_type: str,
        mode: str,
        runtime: str,
        runtime_version: str,
        gpu_name: str,
    ) -> Optional[CatalogueCell]:
        """The measured cell for exactly this file, configuration, runtime
        version and GPU model, or None."""
        env = self.environment
        if (runtime, runtime_version, gpu_name) != (
            env["runtime"],
            env["runtime_version"],
            env["gpu_name"],
        ):
            return None
        model = self.model_by_sha256(sha256)
        if model is None:
            return None
        wanted = (model.key, context_length, kv_cache_type, mode)
        return next(
            (
                c
                for c in self.cells
                if (c.model_key, c.context_length, c.kv_cache_type, c.mode) == wanted
            ),
            None,
        )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"catalogue: {message}")


def _model(key: str, raw: dict) -> CatalogueModel:
    shape = dict(raw["shape"])
    shape["notes"] = tuple(shape.get("notes", ()))
    sha = raw["sha256"]
    _require(
        isinstance(sha, str) and len(sha) == 64 and set(sha) <= set("0123456789abcdef"),
        f"{key}: sha256 must be 64 lowercase hex characters",
    )
    _require(isinstance(raw["size_bytes"], int) and raw["size_bytes"] > 0, f"{key}: bad size")
    return CatalogueModel(key, raw["gguf_file"], raw["size_bytes"], sha, ModelShape(**shape))


def _cell(raw: dict, models: Mapping[str, CatalogueModel]) -> CatalogueCell:
    cell = CatalogueCell(
        raw["model"],
        raw["context_length"],
        raw["kv_cache_type"],
        raw["mode"],
        float(raw["measured_mb"]),
        raw["run_id"],
    )
    _require(cell.model_key in models, f"cell for unknown model {cell.model_key!r}")
    _require(cell.kv_cache_type in KV_ELEMENT_BYTES, f"bad kv_cache_type {cell.kv_cache_type!r}")
    _require(cell.mode in MODES, f"bad mode {cell.mode!r}")
    _require(cell.context_length > 0 and cell.measured_mb > 0, "non-positive cell values")
    return cell


def load_catalogue(path: Path = DEFAULT_PATH) -> Catalogue:
    """The validated catalogue. ValueError (or KeyError/TypeError for a
    missing or mistyped field) when the file is malformed."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(raw.get("schema_version") == SCHEMA_VERSION, "unsupported schema_version")
    environment = raw["environment"]
    for key in _ENVIRONMENT_KEYS:
        _require(key in environment, f"environment.{key} is missing")
    models = {key: _model(key, value) for key, value in raw["models"].items()}
    cells = tuple(_cell(c, models) for c in raw["cells"])
    keys = [(c.model_key, c.context_length, c.kv_cache_type, c.mode) for c in cells]
    _require(len(set(keys)) == len(keys), "duplicate cells")
    return Catalogue(MappingProxyType(dict(environment)), MappingProxyType(models), cells)
