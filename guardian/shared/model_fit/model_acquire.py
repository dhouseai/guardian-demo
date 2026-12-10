# component: shared_mimo_hub
# role: model_acquisition
# consumes: guardian/shared/model_fit/hf_hub.py, guardian/shared/model_fit/fit_estimate.py,
#           guardian/shared/model_fit/gguf_metadata.py,
#           guardian/shared/model_fit/llama_cpp_install.py
# produces: FitPreview, AcquireRefused, AcquireFailed, preview, acquire, cached_model,
#           cache_usage, blob_path, default_cache, check_rules
# db_role: none

"""Getting a Hugging Face model onto the machine
(HERA-024-SUB-5-BUG-1-SUB-7; spec Section 4.1, step 0).

1. preview(): estimate the chosen GGUF file from its header alone (a byte
   range, no download) against this machine's budget. A clearly_too_big file
   comes with a suggestion: the largest smaller GGUF in the same repository
   that clearly fits, or failing that one that's borderline.
2. acquire(): download it into a managed cache, only if
   - the preview is for this file at this commit and isn't clearly_too_big;
   - the caller passes the licence it showed the user (license_accepted);
   - a gated repository has a server-side token;
   - the cache's quota and the disk have room for what's left to fetch.
   The download resumes a partial file and is checked against the Hub's size
   and SHA-256 (llama_cpp_install.download), then must parse as GGUF.

The cache is content-addressed: blobs/<sha256>.gguf, beside a <sha256>.json
naming where it came from. The SHA-256 is the fit registry's key (SUB-3).
One acquisition per file at a time: the caller (SUB-4's queue) deduplicates.
Split GGUF files and multimodal projectors aren't acquired in v1.
"""

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from guardian.shared.model_fit.fit_estimate import (
    LLAMA_SERVER_B11228,
    MB,
    VERDICT_BORDERLINE,
    VERDICT_CLEARLY_FITS,
    VERDICT_CLEARLY_TOO_BIG,
    FitEstimate,
    RuntimeProfile,
    classify,
    estimate,
    model_shape,
    reservation_mb,
)
from guardian.shared.model_fit.gguf_metadata import GgufError, read_gguf_file
from guardian.shared.model_fit.hf_hub import HubAccessDenied, HubClient, HubError, HubFile, HubRepo
from guardian.shared.model_fit.llama_cpp_install import InstallFailed, default_root, download

DISK_MARGIN_BYTES = 1_000_000_000  # left free after the download
MAX_SUGGESTION_HEADERS = 3  # header fetches spent looking for a smaller file


class AcquireRefused(RuntimeError):
    """Not downloaded, by rule; the message says what to do instead."""


class AcquireFailed(RuntimeError):
    """The download or its check failed. A partial download is kept for resuming."""


@dataclass(frozen=True)
class FitPreview:
    repo_id: str
    commit: str
    file: HubFile
    context_length: int
    kv_cache_type: str
    mode: str
    budget_mb: float
    estimate: FitEstimate
    verdict: str
    suggestion: Optional[HubFile] = None
    suggestion_estimate: Optional[FitEstimate] = None

    def to_dict(self) -> dict:
        return asdict(self)


def default_cache() -> Path:
    """Beside the llama.cpp builds: %LOCALAPPDATA%\\hera\\models, or
    $XDG_DATA_HOME/hera/models."""
    return default_root().parent / "models"


def blob_path(cache: Path, sha256: str) -> Path:
    return Path(cache) / "blobs" / f"{sha256}.gguf"


def cached_model(cache: Path, file: HubFile) -> Optional[Path]:
    """The cached copy of file, if complete. It was hash-checked when it was
    downloaded, so only its size is checked here."""
    path = blob_path(cache, file.sha256)
    return path if path.is_file() and path.stat().st_size == file.size else None


def cache_usage(cache: Path) -> int:
    """Bytes held under the cache's blobs folder, partial downloads included."""
    blobs = Path(cache) / "blobs"
    return sum(p.stat().st_size for p in blobs.iterdir() if p.is_file()) if blobs.is_dir() else 0


def _model_file(repo: HubRepo, path: str) -> HubFile:
    file = repo.file(path)
    if file.is_split:
        raise AcquireRefused(f"{path} is one part of a split model; v1 takes single files")
    if file.is_projector:
        raise AcquireRefused(f"{path} is a multimodal projector, not a model")
    return file


def _smaller_that_might_fit(repo, file, fit, budget_mb, estimate_of):
    """A smaller model file from repo, with its estimate, or (None, None): the
    largest that clearly fits, else the largest borderline one found.

    Quantisations of one model differ mainly in their weights, so fit's range
    less the difference in file size approximates a candidate's range:
    - fit.low_mb less the whole difference bounds its low end from below, so a
      file above the budget even then is skipped without fetching its header;
    - the high end, less the difference scaled like the range, orders the rest
      (likely fits first). Each suggestion's own header decides, within
      MAX_SUGGESTION_HEADERS fetches."""
    smaller = sorted(
        (f for f in repo.files if f.size < file.size and not (f.is_split or f.is_projector)),
        key=lambda f: f.size,
        reverse=True,
    )

    def saved_mb(f: HubFile) -> float:
        return (file.size - f.size) / MB

    viable = [f for f in smaller if fit.low_mb - saved_mb(f) <= budget_mb]
    high_scale = fit.high_mb / fit.point_mb
    likely = [
        f for f in viable if reservation_mb(fit.high_mb - saved_mb(f) * high_scale) <= budget_mb
    ]
    borderline = (None, None)
    for candidate in (likely + [f for f in viable if f not in likely])[:MAX_SUGGESTION_HEADERS]:
        try:
            candidate_fit = estimate_of(candidate)
        except (GgufError, HubError):
            continue  # not a model this reader and estimator handle
        verdict = classify(candidate_fit, budget_mb)
        if verdict == VERDICT_CLEARLY_FITS:
            return candidate, candidate_fit
        if verdict == VERDICT_BORDERLINE and (
            borderline[0] is None or candidate.size > borderline[0].size
        ):
            borderline = (candidate, candidate_fit)
    return borderline


def preview(
    client: HubClient,
    repo: HubRepo,
    path: str,
    context_length: int,
    budget_mb: float,
    kv_cache_type: str = "f16",
    mode: str = "gen",
    profile: RuntimeProfile = LLAMA_SERVER_B11228,
) -> FitPreview:
    """The fit estimate for repo's file at path, from its header alone.
    GgufError if the file isn't a GGUF the reader and estimator support."""
    file = _model_file(repo, path)

    def estimate_of(f: HubFile) -> FitEstimate:
        shape = model_shape(client.read_header(repo, f))
        return estimate(shape, context_length, kv_cache_type, mode, profile)

    fit = estimate_of(file)
    verdict = classify(fit, budget_mb)
    suggestion = suggestion_fit = None
    if verdict == VERDICT_CLEARLY_TOO_BIG:
        suggestion, suggestion_fit = _smaller_that_might_fit(
            repo, file, fit, budget_mb, estimate_of
        )
    return FitPreview(
        repo.repo_id,
        repo.commit,
        file,
        context_length,
        kv_cache_type,
        mode,
        budget_mb,
        fit,
        verdict,
        suggestion,
        suggestion_fit,
    )


def check_rules(repo: HubRepo, checked: FitPreview, license_accepted: Optional[str]) -> None:
    """acquire()'s refusals that need no request (AcquireRefused), for a caller
    that answers them before it starts a download."""
    if (checked.repo_id, checked.commit) != (repo.repo_id, repo.commit):
        raise AcquireRefused("the preview is for another repository or commit; preview again")
    if checked.verdict == VERDICT_CLEARLY_TOO_BIG:
        hint = f"; try {checked.suggestion.path}" if checked.suggestion else ""
        raise AcquireRefused(
            f"{checked.file.path} needs at least {checked.estimate.low_mb:.0f} MB, over the "
            f"{checked.budget_mb:.0f} MB budget{hint}"
        )
    if license_accepted != repo.license:
        raise AcquireRefused(f"the licence ({repo.license}) must be shown and accepted first")


def _write_provenance(target: Path, repo: HubRepo, file: HubFile) -> None:
    record = {
        "repo_id": repo.repo_id,
        "commit": repo.commit,
        "path": file.path,
        "size": file.size,
        "sha256": file.sha256,
        "license": repo.license,
    }
    sidecar = target.with_suffix(".json")
    temporary = sidecar.with_name(sidecar.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(temporary, sidecar)


def acquire(
    client: HubClient,
    repo: HubRepo,
    checked: FitPreview,
    cache: Path,
    license_accepted: Optional[str],
    quota_bytes: Optional[int] = None,
    disk_free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
) -> Path:
    """The previewed file's path in the cache, downloading it if needed (see
    the module docstring for the rules). AcquireRefused before any download;
    AcquireFailed if the download or its check fails."""
    check_rules(repo, checked, license_accepted)
    file = checked.file
    cached = cached_model(cache, file)
    if cached:
        return cached
    if repo.gated and not client.has_token:
        raise AcquireRefused(
            f"{repo.repo_id} is gated: the server needs a Hugging Face token (HF_TOKEN) "
            "whose account has accepted its terms on huggingface.co"
        )
    target = blob_path(cache, file.sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    remaining = file.size - min(part.stat().st_size if part.is_file() else 0, file.size)
    if quota_bytes is not None and cache_usage(cache) + remaining > quota_bytes:
        raise AcquireRefused(
            f"{file.path} ({file.size / 1e9:.1f} GB) would exceed the model cache's quota "
            f"of {quota_bytes / 1e9:.1f} GB"
        )
    if disk_free(target.parent) < remaining + DISK_MARGIN_BYTES:
        raise AcquireRefused(
            f"{target.parent} needs {(remaining + DISK_MARGIN_BYTES) / 1e9:.1f} GB free"
        )
    try:
        download(client.file_url(repo, file), target, file.size, file.sha256, client.open_file)
    except HubAccessDenied as exc:
        raise AcquireRefused(
            f"{repo.repo_id}: the token has no access; accept its terms on huggingface.co ({exc})"
        ) from exc
    except (InstallFailed, HubError) as exc:
        raise AcquireFailed(str(exc)) from exc
    try:
        read_gguf_file(target)
    except GgufError as exc:
        target.unlink()
        raise AcquireFailed(
            f"{file.path} matches its SHA-256 but isn't usable GGUF: {exc}"
        ) from exc
    _write_provenance(target, repo, file)
    return target
