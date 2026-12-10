# component: llm_client
# role: llm_completion_wire_format
# consumes: guardian/shared/constants.py, guardian/shared/model_host/provenance.py,
#           guardian/shared/model_host/errors.py, guardian/shared/vram_scheduler.py
# produces: LLMResponse, completion_body, input_truncated, raise_for_status, completion_response,
#           SAMPLING_FIELDS, OUTPUT_BOUND_FIELD, GENERATION_FIELDS
# db_role: none

"""An OpenAI-spec chat completion's request body, the status rule for its
answer and HERA's record of it (split out of llm_client.py, which
re-exports LLMResponse). chat_completion and role_completion share them.

A governed role call's answer (Phase 3 S8, governed_inference) also carries
the model host's ExecutionProvenance for the execution that produced it,
and its metadata envelope adds that record as as_dict() gives it, under the
same key ATDP's metadata_json uses (ATDP_PROVENANCE_KEY).

Phase 4 P4-S4: a role call may carry explicit sampling (completion_body's
sampling, SAMPLING_FIELDS only), and the answer keeps the evidence a
verified run is classified on (verified_run): the exact request's SHA-256,
whether an input message was truncated, finish_reason, the runtime's
system_fingerprint and the hidden reasoning's SHA-256 and length (never its
text). The metadata envelope is unchanged.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Optional, Tuple

from guardian.shared.constants import L_OBS_MAX_CHARS
from guardian.shared.model_host.errors import FitCheckInProgress
from guardian.shared.model_host.provenance import ATDP_PROVENANCE_KEY, ExecutionProvenance
from guardian.shared.vram_scheduler import VramLockBusy

# The only generation parameters a request may carry (P4-S4), plus its
# output bound (P4-SEC F14: AISVS C7.1.2), which isn't sampling.
SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "min_p", "seed")
OUTPUT_BOUND_FIELD = "max_tokens"
GENERATION_FIELDS = (*SAMPLING_FIELDS, OUTPUT_BOUND_FIELD)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model_id: str
    base_url: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    provenance_hash: str
    timestamp: str
    # True when the local GPU reservation's lease was lost mid-request, so
    # another holder may have shared the GPU (HERA-024-SUB-6A, R4).
    vram_lease_lost: bool = False
    # The model host's record of the execution (Phase 3 S7/S8): a governed
    # role call's only. provenance_hash above is a digest of the exchange,
    # not this.
    provenance: Optional[ExecutionProvenance] = None
    # P4-S4 evidence (verified_run). request_sha256 is of the exact body
    # sent; input_truncated is None when the caller didn't check; the
    # reasoning is llama-server's reasoning_content, digested only.
    request_sha256: Optional[str] = None
    input_truncated: Optional[bool] = None
    finish_reason: Optional[str] = None
    runtime_fingerprint: Optional[str] = None
    reasoning_sha256: Optional[str] = None
    reasoning_chars: int = 0

    def as_metadata_envelope(self) -> dict:
        """Return the subset of the ATDP m_t envelope this module can
        populate. session_id/tenant_id/harness_fingerprint are added by
        the caller (this module has no concept of a session).
        vram_lease_lost is added only when true, and the execution
        provenance only when there is one."""
        envelope = {
            "model_id": self.model_id,
            "base_url": self.base_url,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
            "provenance_hash": self.provenance_hash,
            "timestamp": self.timestamp,
        }
        if self.vram_lease_lost:
            envelope["vram_lease_lost"] = True
        if self.provenance is not None:
            envelope[ATDP_PROVENANCE_KEY] = self.provenance.as_dict()
        return envelope


def completion_body(messages: list, model: str, sampling: Optional[Mapping] = None) -> bytes:
    """The request body: each string content truncated to L_OBS_MAX_CHARS.
    Without sampling it's exactly {"model", "messages"}; with it, those
    fields are added as given. ValueError for a field outside
    GENERATION_FIELDS (the sampling fields and the output bound)."""
    body = {"model": model, "messages": _truncated(messages)[0]}
    if sampling is not None:
        unknown = sorted(set(sampling) - set(GENERATION_FIELDS))
        if unknown:
            raise ValueError(f"not a sampling field: {unknown}")
        body.update(sampling)
    return json.dumps(body).encode("utf-8")


def input_truncated(messages: list) -> bool:
    """Whether completion_body truncates any of messages' contents: the
    same rule (_truncated), so the two can't disagree."""
    return _truncated(messages)[1]


def _truncated(messages: list) -> Tuple[list, bool]:
    """(messages with each string content cut to L_OBS_MAX_CHARS, whether
    any was cut): the one truncation rule for a request."""
    cut = [
        {**m, "content": m["content"][:L_OBS_MAX_CHARS]} if isinstance(m.get("content"), str) else m
        for m in messages
    ]
    return cut, any(
        a.get("content") != b.get("content") for a, b in zip(messages, cut, strict=True)
    )


def raise_for_status(status: int, model: str, host_served: bool) -> None:
    """The one status rule for a completion's answer: from the model host,
    409 is FitCheckInProgress and 503 VramLockBusy, so callers degrade as
    for a busy local lock; any other non-2xx is a RuntimeError."""
    if host_served and status == 409:
        raise FitCheckInProgress(f"model host refused {model!r}: a fit check holds the GPU")
    if host_served and status == 503:
        raise VramLockBusy(f"model host has no GPU room for {model!r}")
    if status < 200 or status >= 300:
        raise RuntimeError(f"llm_client received non-2xx status {status}")


def completion_response(
    model: str,
    base_url: str,
    body: bytes,
    response_body: bytes,
    latency_ms: float,
    vram_lease_lost: bool = False,
    provenance: Optional[ExecutionProvenance] = None,
    truncated: Optional[bool] = None,
) -> LLMResponse:
    """The LLMResponse for a 2xx answer (response_body) to body; truncated
    is input_truncated()'s answer for its messages, if the caller checked."""
    parsed = json.loads(response_body)
    choice = parsed["choices"][0]
    reasoning = choice["message"].get("reasoning_content")
    reasoning = reasoning if isinstance(reasoning, str) else None
    fingerprint = parsed.get("system_fingerprint")
    return LLMResponse(
        content=choice["message"]["content"],
        model_id=model,
        base_url=base_url,
        prompt_tokens=parsed["usage"]["prompt_tokens"],
        completion_tokens=parsed["usage"]["completion_tokens"],
        latency_ms=latency_ms,
        provenance_hash=hashlib.sha256(body + response_body).hexdigest(),
        timestamp=datetime.now(timezone.utc).isoformat(),
        vram_lease_lost=vram_lease_lost,
        provenance=provenance,
        request_sha256=hashlib.sha256(body).hexdigest(),
        input_truncated=truncated,
        finish_reason=choice.get("finish_reason"),
        runtime_fingerprint=fingerprint if isinstance(fingerprint, str) else None,
        reasoning_sha256=_sha256(reasoning),
        reasoning_chars=len(reasoning or ""),
    )


def _sha256(text: Optional[str]) -> Optional[str]:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()
