# component: query_api
# role: ingestion_entry_gateway
# consumes: guardian/shared/mock_vram.py, memory/long_term/state.json,
#           guardian/query_api/sse_response.py,
#            guardian/query_api/write_auth.py
# produces: fastapi_service_endpoints
# db_role: file_backed_json_read_write

import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

import redis
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from guardian.query_api import write_auth
from guardian.query_api.sse_response import STREAM_RESPONSES, install_lifecycle, sse_response
from guardian.shared.anonymous_session import ANONYMOUS_SESSION_HEADER, stream_session
from guardian.shared.auth_manager import AuthManager
from guardian.shared.event_broker import SQLiteWALBroker
from guardian.shared.event_pb2 import QueryIngestedEvent
from guardian.shared.mock_vram import MockVramSemaphore
from guardian.shared.query_api_state import (  # noqa: F401 — STATE_FILE/TEMP_STATE_FILE re-exported for existing patch sites
    STATE_FILE,
    TEMP_STATE_FILE,
    check_state_accessible,
    load_state,
    save_state,
    truncate_query,
)
from guardian.shared.query_pipeline import (
    QueryStreamRequest,
    resolve_stream_identity,
    stream_query_trajectory,
)
from guardian.shared.redis_connection import get_redis_client, required_redis_factory
from guardian.shared.workspace_provisioner import WorkspaceProvisioner

broker = SQLiteWALBroker()
# HERA-019-SUB-3: verifies the same RS256 tokens auth_api/service.py issues
# (see auth_manager.py's HERA-019 note on sharing keys via GUARDIAN_JWT_*_KEY_PEM).
auth_manager = AuthManager(redis_client=get_redis_client(), redis_factory=required_redis_factory())
provisioner = WorkspaceProvisioner()

logger = logging.getLogger("query_api")
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())
logger.propagate = False
logger.info("Ingestion Gateway initialized with structured logging schema")

RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "10"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))


class IngestRequest(BaseModel):
    query: str = Field(..., description="The SQL query to ingest")
    client_id: str = Field(..., description="Unique identifier for the client")


# Thread-safe sliding window rate limiter
_rate_lock = threading.Lock()
_state_lock = threading.Lock()
_rate_windows: Dict[str, List[float]] = {}


def _check_rate_limit(client_id: str) -> bool:
    """Return True if request is allowed, False if rate-limited."""
    now = datetime.now(timezone.utc).timestamp()
    with _rate_lock:
        timestamps = _rate_windows.get(client_id, [])
        cutoff = now - RATE_LIMIT_WINDOW
        timestamps = [t for t in timestamps if t > cutoff]
        if len(timestamps) >= RATE_LIMIT_MAX:
            _rate_windows[client_id] = timestamps
            return False
        timestamps.append(now)
        _rate_windows[client_id] = timestamps
        return True


app = FastAPI()
install_lifecycle(app)  # P4-SEC F16: refuse to start unguarded; Q17-P: anonymous sweeper


@app.exception_handler(redis.exceptions.RedisError)
async def redis_unavailable(request: Request, exc: redis.exceptions.RedisError) -> JSONResponse:
    """A required Redis (GUARDIAN_REDIS_URL) is unreachable or failing — see
    AuthManager's redis_factory. Retryable, so 503, never a 500."""
    return JSONResponse(
        status_code=503,
        content={"detail": "session store unavailable"},
        headers={"Retry-After": "5"},
    )


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Rate limits by x-client-id; POST /ingest is limited per verified caller in its route."""
    client_id = request.headers.get("x-client-id", "anonymous")
    is_ingest = request.url.path == "/ingest" and request.method == "POST"
    if not is_ingest and not _check_rate_limit(client_id):
        logger.warning("Rate limit exceeded for client_id=%s", client_id)
        return JSONResponse(
            status_code=429,
            content={"detail": "Too Many Requests"},
            headers={"content-type": "application/json"},
        )
    try:
        response = await call_next(request)
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={"detail": e.detail},
            headers={"content-type": "application/json"},
        )
    return response


# HERA-015-SUB-0: the frontend (Vite, whichever localhost port it lands
# on — 5173 for `npm run dev`, 4173 for `npm run preview`, or another one
# if those are taken) calls this service directly from the browser, so
# CORS must be explicit. A regex on the origin (rather than a fixed port
# list) avoids re-breaking this every time Vite picks a different port.
# Added last (after rate_limit_middleware above) so Starlette treats it
# as the outermost middleware and every response, including 429s,
# carries the CORS headers.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[ANONYMOUS_SESSION_HEADER],  # P4-SEC F10b #4: the issued session ID
)


@app.get("/health")
async def health_check():
    """Health check endpoint verifying database accessibility."""
    if check_state_accessible():
        return JSONResponse(
            status_code=200, content={"status": "healthy", "database": "accessible"}
        )
    return JSONResponse(
        status_code=503, content={"status": "unhealthy", "database": "inaccessible"}
    )


@app.post("/ingest")
async def ingest(request: IngestRequest, claims: dict = Depends(write_auth.require_caller)):
    """Ingest a query. P4-SEC F04: verified callers only, limited and recorded per caller."""
    caller = {"tenant_id": claims["tenant_id"], "user_id": claims["sub"]}
    rate_key = f"{caller['tenant_id']}/{caller['user_id']}"  # not client_id: the caller picks it
    if not _check_rate_limit(rate_key):
        logger.warning("Rate limit exceeded for %s", rate_key)
        raise HTTPException(status_code=429, detail="Too Many Requests")
    with MockVramSemaphore(component_name="query_api", required_vram_gb=2.0):
        try:
            if len(request.query.strip()) == 0:
                raise HTTPException(status_code=400, detail="Query must not be empty")
            if len(request.client_id.strip()) == 0:
                raise HTTPException(status_code=400, detail="client_id must not be empty")

            processed_query = truncate_query(request.query)
            timestamp = datetime.now(timezone.utc).isoformat()

            # One atomic-with-respect-to-other-requests critical section, so
            # concurrent requests can't lose each other's execution_traces.
            with _state_lock:
                state = load_state()
                state.setdefault("execution_traces", []).append(
                    {
                        "client_id": request.client_id,
                        **caller,
                        "query": processed_query,
                        "timestamp": timestamp,
                    }
                )
                save_state(state)

            event_id = f"event_{uuid.uuid4()}"
            serialized_payload = QueryIngestedEvent(
                query_id=event_id,
                client_id=request.client_id,
                raw_query=processed_query,
                timestamp=timestamp,
                **caller,
            ).SerializeToString()
            publish_ok = broker.publish_event(event_id, "QUERY_INGESTED", serialized_payload)
            if not publish_ok:
                logger.error("Failed to publish event_id=%s to broker", event_id)
                raise HTTPException(status_code=500, detail="Failed to publish ingestion event")

            logger.info(
                "Ingested event_id=%s caller=%s client_id=%s query_len=%d",
                event_id,
                rate_key,
                request.client_id,
                len(processed_query),
            )

            return JSONResponse(
                status_code=202,
                content={
                    "status": "accepted",
                    "query_id": event_id,
                    "query": processed_query,
                    "client_id": request.client_id,
                    "timestamp": timestamp,
                },
            )
        except HTTPException:
            raise
        except Exception as e:
            logger.error("Ingestion failed: %s", str(e), exc_info=True)
            raise HTTPException(
                status_code=500, detail="Internal server error during ingestion"
            ) from e


@app.post("/query/stream", responses=STREAM_RESPONSES)
async def query_stream(
    request: QueryStreamRequest,
    http_request: Request,
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = None,
    last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
):
    """SSE trajectory stream (Milestones 7 & 19). Pipeline logic, including
    the token-vs-anonymous decision, is in guardian/shared/query_pipeline.py
    (Thin Gateway); the response and its refusals, in sse_response.py. An
    anonymous session's ID is HERA's own, returned in a header (anonymous_session)."""
    try:
        tenant_id, user_id, permitted_tools, authenticated = resolve_stream_identity(
            request, authorization, token, auth_manager=auth_manager, provisioner=provisioner
        )
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    if not tenant_id:
        raise HTTPException(status_code=400, detail="tenant_id is required")

    session_id, headers = stream_session(request.session_id, authenticated)
    trajectory = stream_query_trajectory(
        request.query,
        tenant_id,
        session_id,
        user_id=user_id,
        permitted_tools=permitted_tools,
        last_event_id=last_event_id,
        authenticated=authenticated,
    )
    return await sse_response(trajectory, http_request, headers)
