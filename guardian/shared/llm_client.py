# component: llm_client
# role: vendor_agnostic_openai_gateway
# consumes: guardian/shared/hardware_scheduler.py, guardian/shared/gpu_lease.py,
#           guardian/shared/llm_endpoints.py,
#           guardian/shared/llm_reservation.py, guardian/shared/llm_response.py,
#           guardian/shared/governed_inference.py
# produces: chat_completion_responses, atdp_metadata_envelope_fields
# db_role: none

"""Vendor-agnostic OpenAI-spec LLM client with VRAM-lock-aware routing.

Local base_urls (LOCAL_HOSTS: localhost, 127.0.0.1, ::1, 0.0.0.0) hold a HardwareScheduler
reservation for the duration of the request; cloud base_urls bypass it
entirely, per Milestone 7 System Identity Law #4 and Law #9. The
reservation's size and tier come from the model's measured row in
model_reservations (HERA-024-SUB-5): Tier 1 (exclusive) for the 14B teacher,
Tier 2 (shared) otherwise, so the cumulative budget (the machine's published
one, else USABLE_MB) and the Sequential Evacuation Rule see every local call.
This machine's own fit-check result, published by the model host at its
effective tier, comes before the table (HERA-024-SUB-5-BUG-1 D14; Phase 3
Q2). A local model with no measurement needs an explicit required_vram_gb,
instead of silently reserving a guessed amount; it's reserved at Tier 1, and
refused for a model the host has a result for. The reservation's lease is
renewed for the whole request, up to the R3 maximum hold (HERA-024-SUB-6A);
if it's lost anyway, the request still completes and the response is
flagged vram_lease_lost (R4). The default
transport times out after REQUEST_TIMEOUT_S, inside that maximum hold, so a
hung local request can't outlive its reservation.

A base_url that is the model host (GUARDIAN_MODEL_HOST_URL, HERA-024-SUB-6B)
reserves nothing per request: the host holds each loaded model's resident
reservation. Its 503 (no GPU room) is raised as VramLockBusy and its 409 as
FitCheckInProgress, so callers degrade exactly as for a busy local lock.

A live role's call (Phase 3 S8: the worker, D-09) is role_completion(), not
chat_completion(): the model host resolves the role and serves its bound
model, and the answer carries the host's execution provenance
(governed_inference). chat_completion() names a model, not a role.

The endpoint rules are in llm_endpoints, the local reservation in
llm_reservation and the response record in llm_response; this module
re-exports their public names, so existing imports are unchanged.
"""

import logging
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Callable, Optional

# LOCAL_GPU_RESOURCE_NAME moved to constants (HERA-024-SUB-5, to break the
# hardware_scheduler import cycle); re-exported here for existing importers.
from guardian.shared.constants import L_OBS_MAX_CHARS, LOCAL_GPU_RESOURCE_NAME  # noqa: F401
from guardian.shared.governed_inference import role_completion
from guardian.shared.gpu_lease import REQUEST_MAX_HOLD_S
from guardian.shared.hardware_scheduler import HardwareScheduler, hardware_vram_lock
from guardian.shared.llm_endpoints import (  # noqa: F401  (re-exported)
    LOCAL_HOSTS,
    MODEL_HOST_TOKEN_ENV,
    MODEL_HOST_URL_ENV,
    is_local_endpoint,
    is_model_host_endpoint,
    origin,
)
from guardian.shared.llm_reservation import local_reservation  # noqa: F401  (re-exported)
from guardian.shared.llm_response import (  # noqa: F401  (re-exported)
    LLMResponse,
    completion_body,
    completion_response,
    raise_for_status,
)

LOCAL_RESERVATION_PREFIX = "llm"
# The default transport's socket timeout. urlopen had none, so a hung local
# server held the request past REQUEST_MAX_HOLD_S, after which its lease
# lapsed while it still waited. The timeout applies to each blocking socket
# operation, not the whole request; a non-streaming completion sends nothing
# until it's done, so the read is the wait that matters. The minute's margin
# covers the connect and the body read (HERA-024-SUB-6A review follow-up).
REQUEST_TIMEOUT_S = REQUEST_MAX_HOLD_S - 60

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(
        self,
        redis_client,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        transport: Optional[Callable[[str, bytes, dict], tuple]] = None,
        timeout_s: float = REQUEST_TIMEOUT_S,
        model_host_url: Optional[str] = None,
        model_host_token: Optional[str] = None,
    ):
        """timeout_s bounds the default transport's socket waits; an injected
        transport handles its own. ValueError unless it's positive and at
        most REQUEST_MAX_HOLD_S, beyond which a local request's reservation
        stops being renewed while the request still waits. model_host_url
        (default: GUARDIAN_MODEL_HOST_URL) identifies the model host; if it isn't a
        valid absolute URL, ValueError for a local base_url (it could be the
        host) and a warning otherwise. model_host_token (default:
        GUARDIAN_MODEL_HOST_TOKEN) is the bearer token sent to the host, in place
        of api_key, which is never sent there. A transport returns (status,
        body) or (status, body, headers); a role call's provenance is read
        from the headers (the default transport returns them)."""
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= REQUEST_MAX_HOLD_S
        ):
            raise ValueError(f"timeout_s must be in (0, {REQUEST_MAX_HOLD_S}], got {timeout_s!r}")
        self.timeout_s = timeout_s
        self.redis_client = redis_client
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        if not self.base_url:
            raise ValueError("base_url must be provided or OPENAI_BASE_URL set")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.transport = transport or self._default_transport
        self.model_host_url = model_host_url or os.environ.get(MODEL_HOST_URL_ENV)
        self.model_host_token = (
            model_host_token
            if model_host_token is not None
            else os.environ.get(MODEL_HOST_TOKEN_ENV, "")
        )
        if self.model_host_url:
            try:
                origin(self.model_host_url)
            except ValueError as exc:
                # Only a local client could be talking to the host; a cloud
                # client isn't stopped by a bad value it would never use.
                if is_local_endpoint(self.base_url):
                    raise ValueError(
                        f"model_host_url / {MODEL_HOST_URL_ENV} is invalid: {exc}"
                    ) from None
                logger.warning(
                    "ignoring invalid %s (%s): base_url %s isn't local",
                    MODEL_HOST_URL_ENV,
                    exc,
                    self.base_url,
                )
                self.model_host_url = None

    def _default_transport(self, url: str, body_bytes: bytes, headers: dict) -> tuple:
        """(status, body, headers), the headers as a dict."""
        request = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return response.status, response.read(), dict(getattr(response, "headers", {}))
        except urllib.error.HTTPError as exc:
            # urlopen() raises on any non-2xx status instead of returning
            # it, which otherwise makes chat_completion's own "if status <
            # 200 or status >= 300: raise RuntimeError" branch dead code
            # for every real (non-test-injected) transport. Converting it
            # back into a plain (status, body) tuple here lets that one
            # check handle both cases uniformly.
            return exc.code, exc.read(), dict(exc.headers or {})

    def chat_completion(
        self,
        messages: list,
        model: str,
        component_name: str,
        required_vram_gb: Optional[float] = None,
        vram_reserved_by_caller: bool = False,
    ) -> LLMResponse:
        """For a local endpoint, holds local_reservation(model,
        required_vram_gb) around the request, under a per-request name
        (f"llm_{component_name}_{random}", so concurrent requests from one
        component contend only through the budget). VramLockBusy (unchanged
        for callers) when the budget or the other tier refuses it;
        ValueError, before any request, for an unmeasured model without an
        override. vram_reserved_by_caller=True skips the reservation, for a
        caller that already holds one covering this call (e.g. inside an
        exclusive section, whose hold would otherwise refuse the caller's
        own request). The reservation is renewed
        for up to hardware_vram_lock's default R3 request limit (15 minutes);
        a lost lease sets vram_lease_lost. A transport error, such as the
        default transport's timeout, propagates after the reservation is
        released. Through the model host no reservation is taken here (the
        host holds the model's resident one, and required_vram_gb is
        ignored); the host's 503 raises VramLockBusy and its 409
        FitCheckInProgress. A live role's call is role_completion()."""
        body = completion_body(messages, model)
        url = f"{self.base_url.rstrip('/')}/v1/chat/completions"
        host_served = is_model_host_endpoint(self.base_url, self.model_host_url)
        headers = self.request_headers(host_served)

        lease_lost = False
        if is_local_endpoint(self.base_url) and not vram_reserved_by_caller and not host_served:
            reservation_mb, tier = local_reservation(model, required_vram_gb, self.redis_client)
            name = f"{LOCAL_RESERVATION_PREFIX}_{component_name}_{uuid.uuid4().hex[:12]}"
            start = time.monotonic()
            scheduler = HardwareScheduler(self.redis_client)
            with hardware_vram_lock(
                scheduler, name, required_vram_mb=reservation_mb, tier=tier
            ) as lease:
                answer = self.transport(url, body, headers)
            lease_lost = lease.lease_lost
        else:
            start = time.monotonic()
            answer = self.transport(url, body, headers)
        latency_ms = (time.monotonic() - start) * 1000.0
        status, response_body = answer[0], answer[1]
        raise_for_status(status, model, host_served)
        return completion_response(
            model, self.base_url, body, response_body, latency_ms, vram_lease_lost=lease_lost
        )

    def request_headers(self, host_served: bool) -> dict:
        """A completion request's headers: to the model host, its own token
        (if any); anywhere else, api_key, which is never sent to the host."""
        headers = {"Content-Type": "application/json"}
        if not host_served:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.model_host_token:
            headers["Authorization"] = f"Bearer {self.model_host_token}"
        return headers

    def role_completion(self, role: str, messages: list, model: str, sampling=None) -> LLMResponse:
        """A live role's completion (Phase 3 S8), governed by the model host:
        model is the key HERA core asks for (the requested_key); the host
        serves the role's bound model, and .provenance is its record of that
        execution. sampling (P4-S4) is the request's explicit sampling
        fields, if any. Refused (ValueError) unless base_url is the model
        host; never served any other way. See governed_inference."""
        return role_completion(self, role, messages, model, sampling)
