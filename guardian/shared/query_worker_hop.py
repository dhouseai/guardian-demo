# component: shared_mimo_hub
# role: query_governed_worker_hop
# consumes: guardian/shared/llm_client.py, guardian/shared/llm_endpoints.py,
#           guardian/shared/search_tools.py, guardian/shared/query_stream_identity.py,
#           guardian/shared/atdp_logger.py, guardian/shared/data_proxy.py,
#           guardian/shared/request_cancel.py, guardian/shared/verified_run.py
# produces: governed_worker_client, ask_worker, WorkerAnswer, step_metadata, refuse_logged_run,
#           log_worker_step, WORKER_MAX_TOKENS
# db_role: posix_atomic_file_backed

"""Phase 4 P4-1: the MVP's worker hop. After the retrieval hop, the query
pipeline has the worker role (D-09) summarize the retrieved evidence for
the query, through the existing governed path:

    SearchEngine.summarize_response -> LLMClient.role_completion("worker", ...)
    -> the model host (X-HERA-Role: worker) -> S5 role resolution
    -> S7 use_with_provenance -> the bound model's llama-server

The step it logs carries the host's ExecutionProvenance twice, through the
existing mechanisms only: its ATDP step metadata is the answer's
LLMResponse.as_metadata_envelope() (execution_provenance included) less
base_url, the model host's internal URL, since that step is also the SSE
payload the client receives; and AgenticDataProxy.intercept_step(
provenance=...) writes it to metadata_json.

There's no ungoverned path. The client's base_url is the model host
(GUARDIAN_MODEL_HOST_URL) and nothing else: no local reservation, no direct
llama-server call, no hard-coded served key (the requested key is the
worker's default binding; the host decides what serves it). The pipeline
asks the worker (ask_worker) before it logs anything for the turn, so a
refusal or transport failure propagates with nothing persisted, and is
never retried or answered locally.

There is no worker hop at all — the turn is the retrieval hop only, as
before Phase 4 — with no model host configured, for an anonymous caller
(whose permitted_tools come from its own request body), for an
authenticated caller whose server-side capabilities don't grant summarize,
or when retrieval returned no results (no evidence, no summary).

P4-S3: given the turn's CancelToken, the client's transport is
request_cancel.cancellable_transport, so a turn whose client went away
shuts its request to the host (which cancels the generation) and raises
RequestCancelled instead of waiting out the answer.

P4-S4 (verified_run): each worker execution is a run. ask_worker gives it a
server-made run_id and seed and sends the worker-default-v1 sampling with
them, and the output bound WORKER_MAX_TOKENS (P4-SEC F14; part of the
hashed request, not of the sampling block); log_worker_step adds the
"sampling" and "run" blocks beside
execution_provenance, with the status classify() gives before the write.
The step's one atomic session-file write persists that status; if it fails,
the turn fails and there's no run. A run_id already in the session is
refused (refuse_logged_run) before the turn logs anything, reading only
each step's run block.
"""

import json
import os
from dataclasses import dataclass
from typing import List, Optional

from guardian.shared.constants import L_OBS_MAX_CHARS
from guardian.shared.llm_client import REQUEST_TIMEOUT_S, LLMClient
from guardian.shared.llm_endpoints import MODEL_HOST_URL_ENV
from guardian.shared.llm_response import OUTPUT_BOUND_FIELD, LLMResponse
from guardian.shared.query_stream_identity import SUMMARIZE_TOOL
from guardian.shared.request_cancel import CancelToken, cancellable_transport
from guardian.shared.search_tools import SearchEngine
from guardian.shared.verified_run import RUN_KEY, RunContext, WorkerRun, new_run, run_ids, stamp_run

WORKER_HOP = 1
# P4-SEC F14 (AISVS C7.1.2): the most tokens one worker answer may generate,
# hidden reasoning included. Observed answers ran 450-950 tokens, the
# longest generation seen 2,532 (P4-S2, P4-S3); the worker's context is
# 32,768 and its prompt at most about 1,300, so without a bound a runaway
# answer could hold the GPU for minutes. A capped answer ends with
# finish_reason "length", so its run is never verified (V4).
WORKER_MAX_TOKENS = 4096


def governed_worker_client(
    permitted_tools: List[str], authenticated: bool, cancel: Optional[CancelToken] = None
) -> Optional[LLMClient]:
    """The worker hop's client, its base_url the model host; None for an
    anonymous caller, a caller who may not summarize, or no model host
    configured. Read on each turn, like runtime.current_served_worker().
    With cancel, the turn's token, cancelling it aborts the request."""
    host_url = os.environ.get(MODEL_HOST_URL_ENV, "").strip()
    if not authenticated or SUMMARIZE_TOOL not in permitted_tools or not host_url:
        return None
    transport = cancellable_transport(cancel, REQUEST_TIMEOUT_S) if cancel is not None else None
    return LLMClient(
        redis_client=None, base_url=host_url, model_host_url=host_url, transport=transport
    )


def evidence_text(results: List[dict]) -> str:
    """The retrieval hop's results as the document the worker summarizes."""
    return "\n\n".join(f"{r['title']}: {r['snippet']}" for r in results)


@dataclass(frozen=True)
class WorkerAnswer:
    """The worker's answer and the run (P4-S4) that produced it."""

    response: LLMResponse
    run: WorkerRun


def ask_worker(
    client: LLMClient, query: str, results: List[dict], run: Optional[WorkerRun] = None
) -> WorkerAnswer:
    """The worker's summary of results for query, with the host's
    provenance, as run (default: a new one): its sampling and seed go in
    the request. Persists nothing; raises whatever the governed call
    raises."""
    run = run or new_run()
    # Summarization reads no corpus: retrieval stays on the pipeline's
    # shared engine, and this one only carries the governed client.
    engine = SearchEngine(corpus=[], llm_client=client)
    text = evidence_text(results)
    fields = {**run.request_fields(), OUTPUT_BOUND_FIELD: WORKER_MAX_TOKENS}
    response = engine.summarize_response(text, query, sampling=fields)
    return WorkerAnswer(response, run)


def step_metadata(response: LLMResponse) -> dict:
    """The worker step's ATDP metadata: the answer's metadata envelope,
    execution_provenance included, without base_url (internal; the step is
    the client's SSE payload)."""
    metadata = response.as_metadata_envelope()
    metadata.pop("base_url", None)
    return metadata


def refuse_logged_run(trajectory_logger, run: WorkerRun) -> None:
    """ValueError if run's run_id is already in trajectory_logger's session.
    Reads each step's run block only (no step is copied). The pipeline calls
    it before the turn's first step is logged; log_worker_step calls it too,
    for a caller that logs the worker step on its own."""
    if run.run_id in run_ids(trajectory_logger.metadata_values(RUN_KEY)):
        raise ValueError(f"run {run.run_id} is already logged in this session")


def log_worker_step(
    answer: WorkerAnswer,
    trajectory_logger,
    data_proxy,
    user_id: str,
    query: str,
    evidence_step_id: int,
    permitted_tools: List[str],
    *,
    authenticated: bool,
    committed: bool,
) -> dict:
    """Log the worker's answer as the turn's next step (hop 1) through
    trajectory_logger (an ATDPTrajectoryLogger) and data_proxy (an
    AgenticDataProxy), and return the logged step. The caller holds the
    session lock. authenticated and committed are the turn's own facts (V1,
    V7), which every caller must state (review round two, #8). ValueError, before anything is
    written, for a run_id the session already has (refuse_logged_run)."""
    response, run = answer.response, answer.run
    refuse_logged_run(trajectory_logger, run)
    context = RunContext(
        trajectory_logger.tenant_id, trajectory_logger.session_id, authenticated, committed
    )
    metadata = stamp_run(step_metadata(response), run, response, user_id, context)
    text = response.content[:L_OBS_MAX_CHARS]
    hidden_state = {"hop": WORKER_HOP, "evidence_step_id": evidence_step_id}
    step_id = trajectory_logger.log_step(
        observation=text,
        hidden_state=hidden_state,
        action={"tool": SUMMARIZE_TOOL, "args": {"query": query}},
        outcome=text,
        reward=0.0,
        metadata=metadata,
    )
    data_proxy.intercept_step(
        tenant_id=trajectory_logger.tenant_id,
        user_id=user_id,
        session_id=trajectory_logger.session_id,
        model_id=response.model_id,
        step_number=step_id,
        observation_raw=text,
        hidden_thought=json.dumps(hidden_state),
        action_name=SUMMARIZE_TOOL,
        action_payload=f"{SUMMARIZE_TOOL}({query!r})",
        action_outcome=json.dumps(text),
        scalar_reward=0.0,
        permitted_tools=permitted_tools,
        provenance=response.provenance,
    )
    return trajectory_logger.get_step(step_id)
