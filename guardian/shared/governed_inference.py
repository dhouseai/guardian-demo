# component: llm_client
# role: governed_local_inference
# consumes: guardian/shared/llm_endpoints.py, guardian/shared/llm_response.py,
#           guardian/shared/model_host/role_wire.py
# produces: role_completion, header
# db_role: none

"""Governed local inference (Phase 3 S8): a live role's chat completion,
served by the model host, with the host's record of what served it.

role_completion(client, role, messages, requested_key) sends the request to
the model host with the role named (role_wire.ROLE_HEADER) and requested_key,
the key HERA core asked for, as the body's "model". The host's server half
(not in this repository) resolves the role to its bound model, serves it
and answers with that execution's
ExecutionProvenance, which comes back on the LLMResponse (.provenance). A
substitution by the host's binding therefore shows: requested_key is what
HERA core asked for, served_key what the host served.

There's no ungoverned path here: no local reservation, no direct
llama-server call and no retry under another key. A client whose base_url
isn't the model host is refused before anything is sent (ValueError). The
host's refusals are raised as the host's own errors:
- governance: RoleNotResolvable (unsupported_role, binding_missing,
  model_missing or model_invalid), WeightsNotVerified (the host's reason)
  and ProvenanceUnavailable, also raised when a 2xx answer carries no valid
  record of this request (the answer is dropped);
- the host busy: FitCheckInProgress (409) and VramLockBusy (503);
- the inference failed: RuntimeError for any other non-2xx answer.
A transport error (the host unreachable, a timeout) propagates unchanged.

P4-S4: sampling (llm_response.SAMPLING_FIELDS) goes into the body as given,
which the host relays unchanged to llama-server; the answer records the
exact body's SHA-256 and whether completion_body truncated an input.
"""

import json
import time

from guardian.shared.llm_endpoints import MODEL_HOST_URL_ENV, is_model_host_endpoint
from guardian.shared.llm_response import (
    LLMResponse,
    completion_body,
    completion_response,
    input_truncated,
    raise_for_status,
)
from guardian.shared.model_host.role_wire import (
    PROVENANCE_HEADER,
    ROLE_HEADER,
    provenance_from_header,
    raise_governance_error,
)


def role_completion(
    client, role: str, messages: list, requested_key: str, sampling=None
) -> LLMResponse:
    """role's completion of messages through client's model host (an
    llm_client.LLMClient), asking for requested_key, with sampling's fields
    if given; see the module docstring for what it raises."""
    if not is_model_host_endpoint(client.base_url, client.model_host_url):
        raise ValueError(
            f"role {role!r} is served only through the model host ({MODEL_HOST_URL_ENV}); "
            f"{client.base_url} isn't it"
        )
    body = completion_body(messages, requested_key, sampling)
    url = f"{client.base_url.rstrip('/')}/v1/chat/completions"
    headers = {**client.request_headers(host_served=True), ROLE_HEADER: role}
    start = time.monotonic()
    answer = client.transport(url, body, headers)
    latency_ms = (time.monotonic() - start) * 1000.0
    status, response_body = answer[0], answer[1]
    if not 200 <= status < 300:
        _raise_refusal(status, response_body, requested_key)
    value = header(answer[2] if len(answer) > 2 else None, PROVENANCE_HEADER)
    record = provenance_from_header(value, role, requested_key)
    return completion_response(
        requested_key,
        client.base_url,
        body,
        response_body,
        latency_ms,
        provenance=record,
        truncated=input_truncated(messages),
    )


def header(headers, name: str):
    """headers' value for name, matched case-insensitively; None without one."""
    wanted = name.lower()
    return next((value for key, value in (headers or {}).items() if key.lower() == wanted), None)


def _raise_refusal(status: int, response_body: bytes, requested_key: str) -> None:
    """A governance refusal as the host's own error; anything else by
    chat_completion's status rule (raise_for_status)."""
    try:
        error = json.loads(response_body).get("error")
    except (TypeError, ValueError, AttributeError, RecursionError):
        error = None
    raise_governance_error(error)
    raise_for_status(status, requested_key, host_served=True)
