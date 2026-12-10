# component: shared_mimo_hub
# role: runtime_build_identity_policy
# consumes: none
# produces: EXACT, COMPATIBLE, TAG_ONLY, MISMATCH, NO_RUNTIME_VERSION, NO_RUNTIME_FINGERPRINT,
#           FINGERPRINT_MISMATCH, FingerprintMismatch, fingerprint_commit, fingerprint_present,
#           fingerprint_reasons, identity_level, limitations
# db_role: none

"""Phase 4 P4-S6 review round two: how much the recorded runtime evidence
proves about the runtime build (the user's identity policy, #2-#4).

llama-server's system_fingerprint is "<tag>" or "<tag>-<commit>", e.g.
"b11228-4364bf723". One format rule serves the run check and the sample
check (#3): the tag must be the recorded runtime_version, and a commit
suffix must be 7 to 40 lowercase hex digits. Anything else (an empty,
short or non-hex suffix, another tag) is FingerprintMismatch.
fingerprint_reasons turns that rule into a run's reasons: the one
fingerprint reason mapping P4-S4's classify() (V2) and P4-S6's run_identity
both use. It centralises that mapping only, not provenance validation:
each caller keeps its own provenance checks, which differ by design.

The level a run's evidence earns against the expected build:
- MISMATCH: another tag, a commit that contradicts the expected one, or a
  measured artifact digest other than an expected one.
- UNAVAILABLE: an artifact digest is expected but none was measured:
  missing evidence, neither proof of equality nor of contradiction (F3).
An expected full commit must be 40 hex digits (check_full_commit, F4).
- EXACT: the fingerprint's commit is the full expected commit; or it agrees
  with it by prefix AND the SHA-256 of the executable measured from the
  serving process (runtime_artifact_sha256) equals an expected artifact
  digest from trusted build provenance. A measured digest alone only says
  which executable ran; it verifies nothing against the expected build.
- COMPATIBLE: an abbreviated commit agreeing with the expected commit by
  prefix (either way: the abbreviation length varies by build host), with
  no pinned artifact digest to confirm it. Compatibility, not exact
  identity, even when a digest was measured.
- TAG_ONLY: the tag matches but no revision was compared (the runtime
  exposed no commit, or none was expected), with or without a digest.
  Partial evidence: it never says which source revision ran.
"""

import re
from typing import List, Optional

EXACT, COMPATIBLE, TAG_ONLY, MISMATCH = "exact", "compatible", "tag_only", "mismatch"
UNAVAILABLE = "artifact_digest_unavailable"  # a pinned digest, but none was measured (F3)
LEVEL_REASONS = {MISMATCH: "build_mismatch", UNAVAILABLE: UNAVAILABLE}  # levels that refuse
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
_FULL = 40
NO_RUNTIME_VERSION, NO_RUNTIME_FINGERPRINT = "no_runtime_version", "no_runtime_fingerprint"
FINGERPRINT_MISMATCH = "fingerprint_mismatch"


def check_full_commit(value: Optional[str]) -> Optional[str]:
    """value, if it is None or a full 40-digit lowercase commit; ValueError
    otherwise, so an abbreviated "full" commit can never yield EXACT (F4)."""
    if value is not None and not (isinstance(value, str) and _FULL_COMMIT.fullmatch(value)):
        raise ValueError(f"expected_full_commit must be 40 lowercase hex digits, got {value!r}")
    return value


class FingerprintMismatch(ValueError):
    """A fingerprint that doesn't name its run's runtime_version in the
    expected format."""


def fingerprint_commit(fingerprint: str, version: str) -> Optional[str]:
    """The commit fingerprint exposes for version, or None if it is the
    bare tag; FingerprintMismatch for anything else."""
    if fingerprint == version:
        return None
    prefix = version + "-"
    if fingerprint.startswith(prefix) and _COMMIT.fullmatch(fingerprint[len(prefix) :]):
        return fingerprint[len(prefix) :]
    raise FingerprintMismatch(f"{fingerprint!r} doesn't name {version!r}")


def fingerprint_present(fingerprint) -> bool:
    """Whether a run recorded a usable fingerprint: a non-empty string."""
    return isinstance(fingerprint, str) and bool(fingerprint)


def fingerprint_reasons(fingerprint, version: Optional[str]) -> List[str]:
    """Why a run's recorded fingerprint doesn't establish that it names the
    run's runtime_version; [] only when it does. Fail-closed: no version is
    NO_RUNTIME_VERSION, never a pass, since nothing was compared. Then
    NO_RUNTIME_FINGERPRINT (not a non-empty string) or FINGERPRINT_MISMATCH
    (fingerprint_commit refuses it)."""
    reasons = [NO_RUNTIME_VERSION] if version is None else []
    if not fingerprint_present(fingerprint):
        return reasons + [NO_RUNTIME_FINGERPRINT]
    if version is None:
        return reasons
    try:
        fingerprint_commit(fingerprint, version)
    except FingerprintMismatch:
        return [FINGERPRINT_MISMATCH]
    return []


def identity_level(
    version: str,
    fingerprint: str,
    expected_build: str,
    expected_commit: Optional[str] = None,
    expected_full_commit: Optional[str] = None,
    artifact_sha256: Optional[str] = None,
    expected_artifact_sha256: Optional[str] = None,
) -> str:
    """The level the recorded (version, fingerprint, artifact digest) earns
    against the expected build. expected_commit is the pinned (possibly
    abbreviated) commit; expected_full_commit the full 40-digit one; an
    expected_artifact_sha256, if given, must equal the measured digest:
    a different one is MISMATCH, none measured is UNAVAILABLE (F3).
    Contradictions are checked first, so missing evidence never hides one."""
    check_full_commit(expected_full_commit)
    if version != expected_build:
        return MISMATCH
    try:
        commit = fingerprint_commit(fingerprint, version)
    except FingerprintMismatch:
        return MISMATCH
    expected = expected_full_commit or expected_commit
    if commit is not None and expected:
        if not (commit.startswith(expected) or expected.startswith(commit)):
            return MISMATCH
    if expected_artifact_sha256:
        if artifact_sha256 is None:
            return UNAVAILABLE
        if artifact_sha256 != expected_artifact_sha256:
            return MISMATCH
    if commit is None or not expected:
        return TAG_ONLY
    if expected_full_commit and len(commit) == _FULL:
        return EXACT  # the full commit, equal (it agrees and has the same length)
    if artifact_sha256 and expected_artifact_sha256:  # equal: checked above
        return EXACT
    return COMPATIBLE


def limitations(
    level: Optional[str],
    flavour: Optional[str],
    artifact_sha256: Optional[str] = None,
    expected_artifact_sha256: Optional[str] = None,
) -> List[str]:
    """What evidence at level (None: no level was earned) can't claim,
    stated rather than implied (round two, #2/#4)."""
    found = []
    if artifact_sha256 is None:
        found.append("no_runtime_artifact_digest")
    else:  # the executable only (a launcher for llama.cpp's Linux builds)
        found.append("shared_libraries_not_hashed")
        if not expected_artifact_sha256:
            found.append("artifact_digest_not_pinned")
    if level != EXACT:
        found.append("runtime_identity_not_exact")
    if level == TAG_ONLY:
        found.append("source_revision_not_compared")
    if flavour is None:
        found.append("runtime_flavour_unknown")
    return found
