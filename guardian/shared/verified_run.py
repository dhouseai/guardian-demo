# component: shared_mimo_hub
# role: verified_run_contract
# consumes: guardian/shared/constants.py, guardian/shared/model_host/provenance.py,
#           guardian/shared/model_host/weights.py, guardian/shared/runtime_build_identity.py,
#           guardian/shared/model_fit/llama_cpp_build.py
# produces: CONTRACT, VERIFIED, UNVERIFIED, WORKER_PROFILE, WorkerRun, RunContext, new_run,
#           stamp_run, classify, classify_persisted, is_worker_step, run_ids,
#           NOT_PINNED_BUILD, BUILD_TAG_ONLY
# db_role: none

"""Phase 4 P4-S4: what a verified run is (decision report S4-D1..D11).

A verified run is one persisted worker execution (the logged worker step)
whose record is enough to say later which model, weights, runtime, request,
sampling, seed and authenticated context produced it. Exact replay is a
capability the record allows on a compatible machine, not a condition.

Each worker execution gets, from HERA core and before the call, a run_id
(UUID4) and a seed (never llama.cpp's random-seed sentinel), sent with the
worker-default-v1 profile (S4-D3: the b11228 defaults it already ran with,
made explicit). The step's metadata then carries two blocks beside the
unchanged execution_provenance (S4-D5): "sampling" (the profile and the
exact values sent) and "run" (identity, tenancy, evidence, status).

classify() is pure: it reads the candidate record and a RunContext (the
session file it goes to and the turn's own facts), never the file. V1-V8:
- V1 governed: an authenticated caller, the worker role;
- V2 identified: a valid execution_provenance, weights_basis verified, a
  runtime_version (a null runtime_flavour is allowed, S4-D8), and the
  run's runtime_fingerprint naming that runtime_version in P4-S6's one
  format (the exit-gate fix of P4-S6 review round one, #1). The reasons
  come from runtime_build_identity.fingerprint_reasons, the fingerprint
  reason mapping run_identity uses too; the provenance checks stay this
  module's own. None recorded is no_runtime_fingerprint, reported even
  when the provenance fails; another tag or a malformed commit suffix is
  fingerprint_mismatch. Then (Q21, the owner's decision of 2026-10-21) it
  must name the pinned build (llama_cpp_build) at COMPATIBLE or better:
  else not_pinned_build, or build_tag_only for a bare tag. EXACT isn't
  required. The contract stays p4-s4.v1 (the format is unchanged; readers
  re-derive). The evidence writer (not in this repository) keeps the level
  and a caller's build;
- V3 sampling explicit: a known profile, its exact values, an integer seed
  that isn't the sentinel;
- V4 complete: finish_reason "stop", no input or output truncated;
- V5 identified run: a UUID4 run_id and the request's SHA-256;
- V6 tenancy: the run's tenant and session are the session file's, with a
  user (no session-to-user binding is enforced, S4-D11);
- V7 not cancelled: the turn committed (P4-S3);
- V8 no unresolved resource error: no lost VRAM lease. On the model-host
  path (every worker run) it can't fail: that path never sets
  vram_lease_lost, and its resource and governance failures raise before
  anything is logged, so V8 holds there by construction. The check guards
  a record from the local-reservation path (review #5).
Persistence isn't a condition: it's the postcondition. The status classify()
gives is written in the step's one atomic session-file write; if that write
fails the run doesn't exist, so no verified run does. A record is verified
iff it's persisted and classifies as verified. A stored status can only
make a record stricter: classify_persisted re-derives the status and
keeps a stored unverified one (review round two, #3). A record without a run block
(P4-1 to P4-S3) is unverified: no_run_record.
"""

import re
import secrets
import uuid
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from guardian.shared.constants import L_OBS_MAX_CHARS
from guardian.shared.model_fit import llama_cpp_build as pin
from guardian.shared.model_host.provenance import (
    ATDP_PROVENANCE_KEY,
    ROLE_WORKER,
    ExecutionProvenance,
)
from guardian.shared.model_host.weights import WEIGHTS_VERIFIED
from guardian.shared.runtime_build_identity import (
    COMPATIBLE,
    EXACT,
    NO_RUNTIME_FINGERPRINT,
    TAG_ONLY,
    fingerprint_present,
    fingerprint_reasons,
    identity_level,
)

CONTRACT = "p4-s4.v1"
PROMPT_TEMPLATE = "summarize-v1"  # search_tools.summarize_response's message
VERIFIED, UNVERIFIED = "verified", "unverified"
RUN_KEY, SAMPLING_KEY = "run", "sampling"
RANDOM_SEED = 2**32 - 1  # llama.cpp's "draw a random seed" (LLAMA_DEFAULT_SEED)
NOT_PINNED_BUILD, BUILD_TAG_ONLY = "not_pinned_build", "build_tag_only"  # V2, Q21
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class SamplingProfile:
    name: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float


PROFILE_FIELDS = ("temperature", "top_k", "top_p", "min_p")
WORKER_PROFILE = SamplingProfile("worker-default-v1", 0.8, 40, 0.95, 0.05)
_PROFILES = {WORKER_PROFILE.name: WORKER_PROFILE}


@dataclass(frozen=True)
class WorkerRun:
    """One worker execution's identity and sampling, fixed before the call."""

    run_id: str
    profile: SamplingProfile
    seed: int

    def request_fields(self) -> dict:
        """The sampling fields the request carries (completion_body's)."""
        values = {name: getattr(self.profile, name) for name in PROFILE_FIELDS}
        return {**values, "seed": self.seed}

    def sampling_record(self) -> dict:
        """The step's "sampling" block: exactly what request_fields sends."""
        return {"profile": self.profile.name, **self.request_fields()}


@dataclass(frozen=True)
class RunContext:
    """What classify() is told rather than reads from the record: the session
    file the record goes to (or came from), and the turn's own facts."""

    tenant_id: str
    session_id: str
    authenticated: bool
    committed: bool


def new_run(profile: SamplingProfile = WORKER_PROFILE) -> WorkerRun:
    """A fresh run: a server-generated run_id and seed (0 .. 2**32 - 2)."""
    return WorkerRun(str(uuid.uuid4()), profile, secrets.randbelow(RANDOM_SEED))


def stamp_run(metadata: dict, run: WorkerRun, response, user_id: str, context: RunContext) -> dict:
    """metadata (the step's, execution_provenance included) plus the
    "sampling" and "run" blocks for run, answered by response (an
    LLMResponse), with the status classify() gives before it's persisted.
    output_truncated is whether the logged answer (L_OBS_MAX_CHARS) is cut."""
    stamped = {**metadata, SAMPLING_KEY: run.sampling_record()}
    stamped[RUN_KEY] = {
        "contract": CONTRACT,
        "run_id": run.run_id,
        "tenant_id": context.tenant_id,
        "user_id": user_id,
        "session_id": context.session_id,
        "request_sha256": response.request_sha256,
        "prompt_template": PROMPT_TEMPLATE,
        "input_truncated": response.input_truncated,
        "output_truncated": len(response.content) > L_OBS_MAX_CHARS,
        "finish_reason": response.finish_reason,
        "runtime_fingerprint": response.runtime_fingerprint,
        "reasoning_sha256": response.reasoning_sha256,
        "reasoning_chars": response.reasoning_chars,
    }
    status, reasons = classify(stamped, context)
    stamped[RUN_KEY].update(status=status, reasons=list(reasons))
    return stamped


def classify(metadata, context: RunContext) -> Tuple[str, Tuple[str, ...]]:
    """(VERIFIED, ()) or (UNVERIFIED, reasons) for a worker step's metadata,
    from its own evidence and context only (see the module docstring)."""
    run = metadata.get(RUN_KEY) if isinstance(metadata, dict) else None
    if not isinstance(run, dict):
        return UNVERIFIED, ("no_run_record",)
    reasons: List[str] = []
    if run.get("contract") != CONTRACT:
        reasons.append("unknown_contract")
    if not context.authenticated:  # V1
        reasons.append("unauthenticated")
    provenance = metadata.get(ATDP_PROVENANCE_KEY)
    reasons += _identified(provenance, run.get("runtime_fingerprint"))  # V1 role, V2
    reasons += _sampling(metadata.get(SAMPLING_KEY))  # V3
    if run.get("finish_reason") != "stop":  # V4
        reasons.append("not_stopped")
    for name in ("input_truncated", "output_truncated"):
        if run.get(name) is not False:
            reasons.append(name)
    if not _is_uuid4(run.get("run_id")):  # V5
        reasons.append("no_run_id")
    digest = run.get("request_sha256")
    if not (isinstance(digest, str) and _SHA256.fullmatch(digest)):
        reasons.append("no_request_digest")
    if (run.get("tenant_id"), run.get("session_id")) != (context.tenant_id, context.session_id):
        reasons.append("tenancy_mismatch")  # V6
    if not (isinstance(run.get("user_id"), str) and run["user_id"]):
        reasons.append("no_user")
    if not context.committed:  # V7
        reasons.append("not_committed")
    if metadata.get("vram_lease_lost"):  # V8
        reasons.append("resource_error")
    return (UNVERIFIED, tuple(reasons)) if reasons else (VERIFIED, ())


def classify_persisted(step, tenant_id: str, session_id: str) -> Tuple[str, Tuple[str, ...]]:
    """classify() for a worker step read back from tenant_id's session file
    session_id, failing closed both ways: VERIFIED only if the evidence
    re-derives as verified AND the status stored at log time is verified.
    The turn's facts (V1, V7) aren't in the record, so the re-derivation
    takes them as held, which they do for the pipeline's records (only an
    authenticated caller's committed turn logs a worker step); a stored
    status recording otherwise (unauthenticated, not_committed) is kept as
    "stored_unverified" plus its stored reasons."""
    metadata = step.get("metadata") if isinstance(step, dict) else None
    metadata = metadata if isinstance(metadata, dict) else {}
    context = RunContext(tenant_id, session_id, authenticated=True, committed=True)
    status, reasons = classify(metadata, context)
    run = metadata.get(RUN_KEY)
    if status == VERIFIED and run.get("status") != VERIFIED:
        stored = run.get("reasons")
        stored = tuple(r for r in stored if isinstance(r, str)) if isinstance(stored, list) else ()
        return UNVERIFIED, ("stored_unverified", *stored)
    return status, reasons


def is_worker_step(step) -> bool:
    """Whether a persisted step is model-derived: it carries a model host's
    execution_provenance or a run block."""
    metadata = step.get("metadata") if isinstance(step, dict) else None
    return isinstance(metadata, dict) and (ATDP_PROVENANCE_KEY in metadata or RUN_KEY in metadata)


def run_ids(runs: Iterable) -> List[str]:
    """The run_ids in runs, steps' "run" blocks (None for a step without
    one): what's already logged, to refuse a duplicate."""
    return [r["run_id"] for r in runs if isinstance(r, dict) and isinstance(r.get("run_id"), str)]


def _identified(provenance, fingerprint) -> List[str]:
    """V1's role and V2: the host's record, then the run's fingerprint by
    runtime_build_identity.fingerprint_reasons (no_runtime_version comes
    from there). A record that failed has no version to compare, so only a
    missing fingerprint is added: never no_runtime_version for a record
    that isn't there."""
    reasons, record = _provenance(provenance)
    if record is None:
        return reasons + ([] if fingerprint_present(fingerprint) else [NO_RUNTIME_FINGERPRINT])
    version = record.runtime.runtime_version
    consistency = fingerprint_reasons(fingerprint, version)
    return reasons + (consistency or _pinned_build(version, fingerprint))


def _pinned_build(version: str, fingerprint: str) -> List[str]:
    """Q21: a consistent fingerprint must also name the pinned build, at
    COMPATIBLE level or better (the tag and a commit agreeing with the
    pinned one); a bare tag compares no revision."""
    level = identity_level(version, fingerprint, pin.PINNED_LLAMA_CPP_BUILD,
                           pin.PINNED_LLAMA_CPP_COMMIT, pin.PINNED_LLAMA_CPP_FULL_COMMIT)
    if level in (EXACT, COMPATIBLE):
        return []
    return [BUILD_TAG_ONLY if level == TAG_ONLY else NOT_PINNED_BUILD]


def _provenance(provenance) -> Tuple[List[str], Optional[ExecutionProvenance]]:
    """The host's record, as from_dict reads it: (reasons, record or None)."""
    if not isinstance(provenance, dict):
        return ["no_provenance"], None
    if provenance.get("weights_basis") != WEIGHTS_VERIFIED:
        return ["weights_not_verified"], None
    try:
        record = ExecutionProvenance.from_dict(provenance)
    except (TypeError, ValueError):
        return ["invalid_provenance"], None
    return ([] if record.role == ROLE_WORKER else ["not_worker_role"]), record


def _sampling(sampling) -> List[str]:
    """V3: a known profile, exactly its values, and a real seed."""
    if not isinstance(sampling, dict):
        return ["no_sampling"]
    profile = _PROFILES.get(sampling.get("profile"))
    if profile is None:
        return ["unknown_sampling_profile"]
    reasons = []
    expected = {"profile", "seed", *PROFILE_FIELDS}
    if set(sampling) != expected or any(
        sampling[name] != getattr(profile, name) for name in PROFILE_FIELDS
    ):
        reasons.append("sampling_mismatch")
    seed = sampling.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= RANDOM_SEED:
        reasons.append("invalid_seed")
    elif seed == RANDOM_SEED:
        reasons.append("sentinel_seed")
    return reasons


def _is_uuid4(value) -> bool:
    try:
        parsed = uuid.UUID(value)
    except (TypeError, ValueError, AttributeError):
        return False
    return parsed.version == 4 and str(parsed) == value
