# component: shared_mimo_hub
# role: per_machine_fit_registry
# consumes: guardian/shared/model_fit/fit_estimate.py, guardian/shared/model_fit/gpu_probe.py,
#           guardian/shared/state_lock.py (get_state_lock), guardian/shared/wiki_writer.py
# produces: FitKey, FitRecord, FitRegistry, ModelDoesNotFit, default_machine_id
# db_role: file_backed_json_write

"""This machine's fit-check results (HERA-024-SUB-5-BUG-1-SUB-3; spec component 5).

One JSON file per result, at memory/long_term/model_fit/{machine_id}/{key}.json
(git-ignored), written atomically under the folder's state lock.

The key is everything a measurement depends on: the GGUF file's SHA-256, the
context length, KV cache type and mode, the runtime and its version, and the
GPU's name, UUID and driver; since A6, also the CUDA driver major version and
the llama.cpp build's CUDA flavour, when known. A result is only ever found by
its full key, so changing any part (a driver update, a re-pinned llama.cpp)
leaves the old result unused rather than trusted: the spec's "stale entries
are ignored". stale() lists them; the caller decides what an
environment change does (A6).

A pre-A6 result (a file with neither A6 part; its key loads with pre_a6) is
history only (F1, Q3): get() never returns it, put() never stores one, and
stale() lists it for A6 as a major change. No A6 key shares its file name.

A result is one of:
- fits, measured: its reservation follows the SUB-5 rule (measured x 1.05,
  rounded up to 100 MB) and fits the budget it was measured against;
- fits, estimated: the clearly_fits path, reserving the estimate's high end
  until a measurement replaces it (spec Section 4.3); or, with carried_from,
  an earlier driver's measurement carried over a minor change (A6) until
  this environment is measured;
- does_not_fit, measured or estimated: with the suggestion, if any.

reservation_mb() is what gating uses (spec Section 4.2's first step): the
reservation for a fitting result, ModelDoesNotFit for a failing one, or None
when this machine has no result for the key. Where it's wired in (llm_client
or the model host) is decision A2 in the close-out questions.
"""

import hashlib
import json
import platform
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from guardian.shared.model_fit.fit_estimate import KV_ELEMENT_BYTES, MODES, reservation_mb

FITS = "fits"
DOES_NOT_FIT = "does_not_fit"
MEASURED = "measured"
ESTIMATED = "estimated"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_BASE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = _BASE_DIR / "memory" / "long_term" / "model_fit"
# The parts of a key that describe the machine and runtime, not the model.
_MACHINE_PARTS = ("runtime", "runtime_version", "gpu_name", "gpu_uuid", "driver_version")
_OPTIONAL_PARTS = ("cuda_driver_major", "runtime_flavour")  # A6; None when unknown


class ModelDoesNotFit(RuntimeError):
    """This machine's fit check refused the configuration."""

    def __init__(self, record: "FitRecord"):
        hint = f"; try {record.suggestion}" if record.suggestion else ""
        super().__init__(
            f"{record.key.gguf_sha256[:12]} at {record.key.context_length} tokens "
            f"({record.key.kv_cache_type} KV) doesn't fit this GPU's {record.budget_mb:.0f} MB "
            f"budget ({record.fit_mode}){hint}"
        )
        self.record = record


def default_machine_id() -> str:
    """A stable, file-name-safe id for this machine: its host name, folded."""
    name = re.sub(r"[^a-z0-9._-]", "-", platform.node().lower()).strip("-.")
    return name or "unknown-machine"


@dataclass(frozen=True)
class FitKey:
    gguf_sha256: str
    context_length: int
    kv_cache_type: str
    mode: str
    runtime: str
    runtime_version: str
    gpu_name: str
    gpu_uuid: str
    driver_version: str
    cuda_driver_major: Optional[int] = None  # e.g. 13, from NVML's 13040
    runtime_flavour: Optional[str] = None  # e.g. "win-cuda-13.4-x64"
    pre_a6: bool = False  # Q3: loaded from a file that never recorded the two above

    def __post_init__(self):
        if not _SHA256.fullmatch(self.gguf_sha256):
            raise ValueError("gguf_sha256 must be 64 lowercase hex digits")
        if isinstance(self.context_length, bool) or not isinstance(self.context_length, int):
            raise ValueError("context_length must be an int")
        if self.context_length < 1:
            raise ValueError("context_length must be positive")
        if self.kv_cache_type not in KV_ELEMENT_BYTES:
            raise ValueError(f"kv_cache_type must be one of {sorted(KV_ELEMENT_BYTES)}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        for name in _MACHINE_PARTS:
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty string")
        major, flavour = self.cuda_driver_major, self.runtime_flavour
        if major is not None and (isinstance(major, bool) or not isinstance(major, int)):
            raise ValueError("cuda_driver_major must be an int or None")
        if flavour is not None and not (isinstance(flavour, str) and flavour):
            raise ValueError("runtime_flavour must be a non-empty string or None")
        if not isinstance(self.pre_a6, bool) or self.pre_a6 and (major, flavour) != (None, None):
            raise ValueError("pre_a6 must be a bool, and a pre-A6 key records neither A6 part")

    @classmethod
    def for_device(
        cls,
        gguf_sha256: str,
        context_length: int,
        kv_cache_type: str,
        mode: str,
        device,
        runtime: str,
        runtime_version: str,
        cuda_driver_major: Optional[int] = None,
        runtime_flavour: Optional[str] = None,
    ) -> "FitKey":
        """The key for a configuration on a GpuDevice (gpu_probe)."""
        return cls(
            gguf_sha256,
            context_length,
            kv_cache_type,
            mode,
            runtime,
            runtime_version,
            device.name,
            device.uuid,
            device.driver_version,
            cuda_driver_major,
            runtime_flavour,
        )

    @property
    def id(self) -> str:
        """The file name: a hash of every part, so no part needs escaping. An
        unknown A6 part is left out (pre-A6 ids are kept) unless both are (Q3)."""
        unknown = [k for k in _OPTIONAL_PARTS if getattr(self, k) is None]
        drop = {"pre_a6", *unknown} if self.pre_a6 or len(unknown) < 2 else {"pre_a6"}
        parts = {k: v for k, v in asdict(self).items() if k not in drop}
        canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def same_model_config(self, other: "FitKey") -> bool:
        return (self.gguf_sha256, self.context_length, self.kv_cache_type, self.mode) == (
            other.gguf_sha256,
            other.context_length,
            other.kv_cache_type,
            other.mode,
        )


@dataclass(frozen=True)
class FitRecord:
    key: FitKey
    verdict: str  # FITS or DOES_NOT_FIT
    fit_mode: str  # MEASURED or ESTIMATED
    budget_mb: float
    measured_mb: Optional[float] = None  # the measurement, or the estimate's high end
    reservation_mb: Optional[int] = None
    suggestion: Optional[str] = None
    model_key: Optional[str] = None  # the id HERA serves it under, if it has one
    recorded_at: str = ""
    tier: Optional[str] = None  # informational only (Phase 3 Q2): the host never reads it
    carried_from: Optional[str] = None  # A6: the id of the measured key this estimate carries

    def __post_init__(self):
        if self.verdict not in (FITS, DOES_NOT_FIT) or self.fit_mode not in (MEASURED, ESTIMATED):
            raise ValueError(f"unknown verdict {self.verdict!r} or mode {self.fit_mode!r}")
        if not (isinstance(self.budget_mb, (int, float)) and self.budget_mb > 0):
            raise ValueError("budget_mb must be positive")
        if self.verdict == FITS:
            if not (isinstance(self.measured_mb, (int, float)) and self.measured_mb > 0):
                raise ValueError("a fitting result needs measured_mb")
            if self.reservation_mb != reservation_mb(self.measured_mb):
                raise ValueError("reservation_mb doesn't follow the x1.05 round-up rule")
            if self.reservation_mb > self.budget_mb:
                raise ValueError("a fitting result's reservation must fit its budget")
        if self.tier not in (None, "exclusive", "shared"):
            raise ValueError(f"unknown tier {self.tier!r}")
        if self.carried_from is not None and (self.verdict, self.fit_mode) != (FITS, ESTIMATED):
            raise ValueError("a carried result is only ever an estimated fit, never a measurement")

    @classmethod
    def fits(
        cls,
        key: FitKey,
        measured_mb: float,
        budget_mb: float,
        fit_mode: str = MEASURED,
        model_key: Optional[str] = None,
        tier: Optional[str] = None,
    ) -> "FitRecord":
        return cls(
            key,
            FITS,
            fit_mode,
            budget_mb,
            measured_mb,
            reservation_mb(measured_mb),
            model_key=model_key,
            tier=tier,
        )

    @classmethod
    def does_not_fit(
        cls,
        key: FitKey,
        budget_mb: float,
        fit_mode: str,
        measured_mb: Optional[float] = None,
        suggestion: Optional[str] = None,
        model_key: Optional[str] = None,
    ) -> "FitRecord":
        return cls(key, DOES_NOT_FIT, fit_mode, budget_mb, measured_mb, None, suggestion, model_key)

    def to_dict(self) -> dict:  # pre_a6 isn't stored: from_dict infers it from the form
        drop = {"pre_a6", *(_OPTIONAL_PARTS if self.key.pre_a6 else ())}
        return {**asdict(self), "key": {k: v for k, v in asdict(self.key).items() if k not in drop}}

    @classmethod
    def from_dict(cls, data: dict) -> "FitRecord":
        key = {**data["key"], "pre_a6": not any(p in data["key"] for p in _OPTIONAL_PARTS)}
        return cls(**{**data, "key": FitKey(**key)})


class FitRegistry:
    def __init__(self, root: Optional[Path] = None, machine_id: Optional[str] = None):
        self.folder = Path(root or DEFAULT_ROOT) / (machine_id or default_machine_id())

    def _path(self, key: FitKey) -> Path:
        return self.folder / f"{key.id}.json"

    def _lock(self):
        from guardian.shared.state_lock import get_state_lock

        return get_state_lock(self.folder)

    def put(self, record: FitRecord) -> FitRecord:
        """Stores record, replacing any result for the same key. A measured
        result is never replaced by an estimated one; a pre-A6 key is refused."""
        from guardian.shared.wiki_writer import atomic_write

        if record.key.pre_a6:
            raise ValueError("a pre-A6 result is history: store the result under an A6 key")
        stamped = replace(record, recorded_at=datetime.now(timezone.utc).isoformat())
        with self._lock():
            existing = self.get(record.key)
            if existing and existing.fit_mode == MEASURED and record.fit_mode == ESTIMATED:
                return existing
            atomic_write(self._path(record.key), json.dumps(stamped.to_dict(), indent=2))
        return stamped

    def get(self, key: FitKey) -> Optional[FitRecord]:
        """The current result for exactly this key, or None: also for an unreadable
        file, and for any pre-A6 key (Q3). Unknown A6 parts match only unknown ones."""
        try:
            record = FitRecord.from_dict(json.loads(self._path(key).read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, KeyError):
            return None
        return record if record.key == key and not key.pre_a6 else None

    def records(self) -> List[FitRecord]:
        found = []
        for path in sorted(self.folder.glob("*.json")) if self.folder.is_dir() else ():
            try:
                found.append(FitRecord.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError, KeyError):
                continue  # a damaged file counts as no result
        return found

    def stale(self, current: FitKey) -> List[FitRecord]:
        """Results for current's model configuration under any other key, every
        pre-A6 one included: ignored by get(), kept as history (A6)."""
        return [r for r in self.records() if r.key.same_model_config(current) and r.key != current]

    def reservation_mb(self, key: FitKey) -> Optional[int]:
        """The reservation for a fitting result; ModelDoesNotFit for a failing
        one; None when this machine has no result for key."""
        record = self.get(key)
        if record is None:
            return None
        if record.verdict == DOES_NOT_FIT:
            raise ModelDoesNotFit(record)
        return record.reservation_mb
