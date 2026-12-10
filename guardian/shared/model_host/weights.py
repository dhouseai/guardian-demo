# component: shared_mimo_hub
# role: model_weights_verification
# consumes: guardian/shared/model_host/identity.py, guardian/shared/model_host/errors.py,
#           guardian/shared/model_fit/llama_cpp_install.py
# produces: WeightsVerifier, WeightsCheck, WEIGHTS_VERIFIED, file_sha256, stable_sha256
# db_role: none

"""Load-time weight verification (Phase 3 Q4, step S6).

Before the model host starts a runtime on a GGUF (the one place the host
launches llama-server, for a model load and for a fit-check measurement), it
hashes the file with SHA-256 and compares the result with the model's
declared weights_sha256, its identity (identity.py). The host verifies
before it reserves the GPU or unloads anything, so the start's check is then
a cache hit. The operator's fit-check command (--record), which has no
declared hash to check, hashes with stable_sha256 before it measures: the
same reads and refusals. These callers are the model host's server half,
which isn't in this repository.
The load is refused, with a WeightsNotVerified subclass naming why, when:
- the model declares no usable weights_sha256 (WeightsIdentityMissing);
- the file is missing, not a regular file, or can't be read
  (WeightsFileUnavailable);
- the file changes while it's being hashed (WeightsFileChanged: may pass
  once it has stopped changing, so a fit check retries it);
- its SHA-256 isn't the declared one (WeightsHashMismatch).

A passed check is remembered in this process's memory only, keyed on the
file's resolved path, size, mtime_ns and, where the platform gives one, its
file identity (st_dev, st_ino). Any change to that key hashes the file
again, and a new host process remembers nothing, so a restart re-verifies.
Failures are never remembered. The accepted boundary (Q4): within one host
lifetime, a replacement that keeps the path, size, mtime_ns and file
identity isn't detected until a restart; deliberate tampering is out of
scope.
"""

import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from guardian.shared.model_fit.llama_cpp_install import sha256_of
from guardian.shared.model_host.errors import (
    WeightsFileChanged,
    WeightsFileUnavailable,
    WeightsHashMismatch,
    WeightsIdentityMissing,
)
from guardian.shared.model_host.identity import ModelIdentity, normalize_sha256

WEIGHTS_VERIFIED = "verified"  # the weights_basis of a load whose file was hashed (Q4)

FileKey = Tuple[str, int, int, int, int]  # resolved path, size, mtime_ns, st_dev, st_ino


def file_sha256(path: Path) -> str:
    """The SHA-256 of the file's bytes, read in chunks (never whole)."""
    return sha256_of(path).hexdigest()


def stable_sha256(
    model_key: str, gguf_path, hash_file: Optional[Callable[[Path], str]] = None
) -> str:
    """The SHA-256 of a model file that didn't change while it was read, or
    WeightsFileUnavailable / WeightsFileChanged. For a caller with no
    declared hash to verify against (the fit-check CLI's --record)."""
    path = _resolved(model_key, gguf_path)
    return _hash_unchanged(model_key, path, _file_key(model_key, path), hash_file or file_sha256)


@dataclass(frozen=True)
class WeightsCheck:
    """A passed verification: the file that was hashed, and what it is.
    weights_basis is what a later provenance record carries (S7). cached:
    an earlier hash in this process covered the same file key."""

    identity: ModelIdentity
    path: Path
    size: int
    mtime_ns: int
    cached: bool = False
    weights_basis: str = WEIGHTS_VERIFIED

    @property
    def weights_sha256(self) -> str:
        return self.identity.weights_sha256


class WeightsVerifier:
    """Verifies a HostedModel's file against its weights_sha256 before it's
    loaded. One per host process; thread-safe (loads run in parallel)."""

    def __init__(self, hash_file: Callable[[Path], str] = file_sha256):
        self._hash_file = hash_file
        self._verified: Dict[FileKey, str] = {}  # file key -> its verified SHA-256
        self._lock = threading.Lock()

    def verify(self, model) -> WeightsCheck:
        """The model's WeightsCheck, or a WeightsNotVerified subclass."""
        key = model.model_key
        try:
            expected = normalize_sha256(model.weights_sha256, f"{key}'s weights_sha256")
        except ValueError as exc:
            raise WeightsIdentityMissing(key, str(exc)) from exc
        path = _resolved(key, model.gguf_path)
        before = _file_key(key, path)
        with self._lock:
            actual = self._verified.get(before)
        cached = actual is not None
        if not cached:
            actual = _hash_unchanged(key, path, before, self._hash_file)
        if actual != expected:
            raise WeightsHashMismatch(key, path, expected, actual)
        if not cached:
            with self._lock:
                self._verified[before] = actual
        return WeightsCheck(ModelIdentity(actual), path, before[1], before[2], cached)


def _resolved(model_key: str, gguf_path) -> Path:
    try:
        return Path(gguf_path).resolve()
    except (OSError, RuntimeError) as exc:  # RuntimeError: a symlink loop (3.12)
        raise WeightsFileUnavailable(model_key, f"can't resolve {gguf_path}: {exc}") from exc


def _hash_unchanged(model_key: str, path: Path, before: FileKey, hash_file) -> str:
    """The file's SHA-256, if its key after the read is still before."""
    try:
        actual = hash_file(path)
    except OSError as exc:
        raise WeightsFileUnavailable(model_key, f"can't read {path}: {exc}") from exc
    if _file_key(model_key, path) != before:
        raise WeightsFileChanged(model_key, f"{path} changed while it was being hashed")
    return actual


def _file_key(model_key: str, path: Path) -> FileKey:
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise WeightsFileUnavailable(model_key, f"model file not found: {path}") from exc
    except OSError as exc:
        raise WeightsFileUnavailable(model_key, f"can't stat {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise WeightsFileUnavailable(model_key, f"not a regular file: {path}")
    return (str(path), info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino)
