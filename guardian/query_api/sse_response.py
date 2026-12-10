# component: query_api
# role: query_stream_sse_response
# consumes: guardian/shared/atdp_logger.py, guardian/shared/vram_scheduler.py,
#           guardian/shared/request_cancel.py, guardian/shared/anonymous_session.py,
#           guardian/shared/anonymous_storage.py, guardian/shared/anonymous_sweep.py,
#           guardian/shared/plugins/startup.py
# produces: sse_response, STREAM_RESPONSES, install_lifecycle
# db_role: none

"""The /query/stream route's response (split out of service.py to keep the
gateway under the 300-line cap, Law #1.1): the trajectory's first chunk is
pre-fetched BEFORE StreamingResponse is constructed (Law #8: once it
starts, the 200 status is already on the wire and can no longer change),
so a refusal raised before any SSE bytes still gets its HTTP status:

- PermissionError (the zero-trust capability gate, or the ACS Guardian's
  denial, acs_client GuardDenied; P4-SEC F16) -> 403;
- GuardUnavailable (no usable Guardian decision: unreachable, slow,
  malformed, unverifiable, a refused handshake; P4-SEC F16) -> 503: the
  protected step didn't run (on_decision_failure deny, startup refuse).
  Both Guardian outcomes answer a fixed body; the reason code (which can
  name keyring, signature or chain state) goes to this log and to HERA's
  decision record only (review finding 8);
- InvalidTrajectoryId (an unsafe tenant/session id) -> 400;
- the model host busy for the governed worker hop (Phase 4 P4-1):
  VramLockBusy (no GPU room), including its subclass FitCheckInProgress (a
  fit check holds the GPU) -> 503 with Retry-After; a retry later can
  succeed;
- AnonymousStorageFull (no room in the anonymous-storage quota, Q17-P;
  nothing was written) -> 503 with Retry-After 600. Any other failure
  stays a 500.

Phase 4 P4-S3: the whole turn, the worker's generation included, runs
before that first chunk, and the server doesn't cancel a handler whose
client has gone. So while it waits, sse_response watches the request for
the client's disconnect. If the client goes first, the turn's task is
cancelled, which cancels its worker call down to llama-server
(request_cancel), and the turn logs nothing, unless it had already
committed (it was being logged), in which case it completes undelivered;
request_cancel's log says which. The answer, 499, reaches no one. Only a
clean http.disconnect counts: if watching for it fails, the turn runs on,
unwatched (review #3). Once the first chunk is out, the turn has been logged
in full, and a later disconnect only stops the stream.
"""

import asyncio
import logging
from typing import AsyncIterator, Dict, Optional

from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from guardian.shared.acs_client.errors import GuardDenied, GuardUnavailable
from guardian.shared.acs_client.guard import check_acs_configuration
from guardian.shared.anonymous_session import ANONYMOUS_SESSION_HEADER
from guardian.shared.anonymous_storage import RETRY_AFTER_S as ANONYMOUS_RETRY_AFTER_S
from guardian.shared.anonymous_storage import AnonymousStorageFull
from guardian.shared.anonymous_sweep import start_anonymous_sweeper, stop_anonymous_sweeper
from guardian.shared.atdp_logger import InvalidTrajectoryId
from guardian.shared.plugins.startup import make_startup_hook
from guardian.shared.vram_scheduler import VramLockBusy

logger = logging.getLogger(__name__)


def install_lifecycle(app, plugin_checks=None) -> None:
    """query_api's startup and shutdown hooks: refuse to start unguarded
    (P4-SEC F16); the plug-in checks, which refuse to start on a package
    version mismatch or a failing security-critical point (S2-03b; until
    S2-18 the point checks are skipped, CT-49); then the anonymous sweeper's
    startup sweep and background thread (Q17-P), stopped at shutdown.
    plugin_checks replaces the plug-in hook (tests)."""
    plugin_hook = plugin_checks or make_startup_hook()
    app.router.on_startup.extend([check_acs_configuration, plugin_hook, start_anonymous_sweeper])
    app.router.on_shutdown.append(stop_anonymous_sweeper)

# The model host's own Retry-After on its 503 (no GPU room; the model host's server half).
# Its 409 for a fit check (FitCheckInProgress) carries none, so 30 s is this
# route's choice there, not the host's.
RETRY_AFTER_S = 30
# "Client closed request" (nginx's code): the answer to a client that left.
CLIENT_CLOSED_REQUEST = 499
GUARD_DENIED_DETAIL = "denied by the ACS Guardian"
GUARD_UNAVAILABLE_DETAIL = "no usable ACS Guardian decision"
# The route's OpenAPI responses: the anonymous session header (P4-SEC F10b #4).
STREAM_RESPONSES = {
    200: {
        "headers": {
            ANONYMOUS_SESSION_HEADER: {
                "description": "Anonymous callers only: the session ID the service issued for this "
                "turn. Send it as the next request's session_id to continue the session.",
                "schema": {"type": "string", "pattern": "^anon-[A-Za-z0-9_-]{43}$"},
            }
        }
    }
}


async def sse_response(
    trajectory: AsyncIterator[str],
    request: Optional[Request] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Response:
    """trajectory (query_pipeline.stream_query_trajectory's generator) as a
    text/event-stream response, or the HTTPException its first chunk raised.
    With request, a client that disconnects before the first chunk cancels
    the turn, and gets a 499 that never arrives. headers are added to the
    stream's own (P4-SEC F10b #4: an anonymous session's issued ID)."""
    try:
        first = await _first_chunk(trajectory, request)
    except _ClientGone:
        logger.info("the client went away before its turn's first event")
        return Response(status_code=CLIENT_CLOSED_REQUEST)
    except GuardDenied as exc:
        logger.warning("ACS Guardian denial: %s at %s", exc.reason, exc.method or "-")
        raise HTTPException(status_code=403, detail=GUARD_DENIED_DETAIL) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except InvalidTrajectoryId as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GuardUnavailable as exc:
        logger.warning("no usable ACS Guardian decision: %s at %s", exc.reason,
                       exc.method or "-")
        raise HTTPException(status_code=503, detail=GUARD_UNAVAILABLE_DETAIL,
                            headers={"Retry-After": str(RETRY_AFTER_S)}) from exc
    except VramLockBusy as exc:
        raise HTTPException(
            status_code=503, detail=str(exc), headers={"Retry-After": str(RETRY_AFTER_S)}
        ) from exc
    except AnonymousStorageFull as exc:
        logger.warning("anonymous turn refused: anonymous storage full")
        raise HTTPException(status_code=503, detail=str(exc),
                            headers={"Retry-After": str(ANONYMOUS_RETRY_AFTER_S)}) from exc
    except StopAsyncIteration:
        first = None

    async def _replay():
        if first is not None:
            yield first
        async for chunk in trajectory:
            yield chunk

    return StreamingResponse(
        _replay(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", **(headers or {})},
    )


class _ClientGone(Exception):
    """The client disconnected before the trajectory's first chunk."""


async def _first_chunk(trajectory: AsyncIterator[str], request: Optional[Request]) -> str:
    """trajectory's first chunk (or its error). _ClientGone, once the turn
    has unwound, if request's client disconnects first. If this task is
    cancelled itself, the turn is cancelled with it."""
    first = asyncio.ensure_future(trajectory.__anext__())
    if request is None:
        return await first
    gone = asyncio.ensure_future(_disconnect(request))
    try:
        await asyncio.wait({first, gone}, return_when=asyncio.FIRST_COMPLETED)
        if not first.done() and gone.exception() is not None:
            # Not a disconnect: the watch failed, so the turn runs on unwatched.
            logger.warning("watching for the client's disconnect failed: %r", gone.exception())
            await asyncio.wait({first})
    finally:
        gone.cancel()
        if gone.done() and not gone.cancelled():
            gone.exception()  # retrieved, whatever it was
        if not first.done():
            first.cancel()  # run_cancellable cancels the turn's token
            await asyncio.wait({first})
    if first.cancelled():
        raise _ClientGone()
    return first.result()


async def _disconnect(request: Request) -> None:
    """Returns once request's client has disconnected. The body has already
    been read, so the next ASGI message is the disconnect."""
    while (await request.receive())["type"] != "http.disconnect":
        pass
