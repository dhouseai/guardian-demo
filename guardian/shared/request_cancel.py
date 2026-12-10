# component: shared_mimo_hub
# role: abandoned_request_cancellation
# consumes: none
# produces: CancelToken, RequestCancelled, cancellable_transport, run_cancellable
# db_role: none

"""Phase 4 P4-S3: cancelling an abandoned request's worker generation.

Before P4-S3, a query_api client that went away left its turn running: the
turn's thread (asyncio.to_thread) kept waiting on the model host for up to
REQUEST_TIMEOUT_S (840 s), and the host kept waiting on llama-server, so
the whole generation ran on the GPU for nobody (P4-S2 problem 2). The
cancellation now travels the same path as the request, one hop at a time,
and each hop gives up by closing its connection to the next:

    the client disconnects -> sse_response cancels the turn's task
    -> run_cancellable cancels the turn's CancelToken
    -> cancellable_transport shuts its socket to the model host
    -> the host's relay (in its server half) sees its client gone and
       shuts its socket to llama-server
    -> llama-server cancels the task whose connection closed

No hop needs a new protocol: closing a connection is the only signal, and
llama-server's own disconnect check is what stops the generation.

A CancelToken settles once: cancel() or commit(), whichever comes first.
The turn commits just before it logs anything, so a cancelled turn logs
nothing and a committed one completes in full, even if its client has left
by then. The token runs each cancel callback once, and repeated cancel()
calls do nothing more.
"""

import asyncio
import http.client
import itertools
import logging
import socket
import threading
import urllib.parse
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

_CANCELLED = "cancelled"
_COMMITTED = "committed"


class RequestCancelled(Exception):
    """The request was abandoned before it committed: nothing was logged,
    and its answer, if any, was dropped."""


class CancelToken:
    """One request's cancellation, settled once from any thread: cancel()
    (the client left) or commit() (the result is about to be logged)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state: Optional[str] = None
        self._callbacks: Dict[int, Callable[[], None]] = {}
        self._keys = itertools.count()

    @property
    def cancelled(self) -> bool:
        return self._state == _CANCELLED

    @property
    def committed(self) -> bool:
        """Whether commit() succeeded (P4-S4: a verified run's V7)."""
        return self._state == _COMMITTED

    def cancel(self) -> bool:
        """Cancels the request unless it has committed or was cancelled
        already; True only for the call that cancelled it. Each registered
        callback runs once, outside the lock, and its errors are logged."""
        with self._lock:
            if self._state is not None:
                return False
            self._state = _CANCELLED
            callbacks = list(self._callbacks.values())
            self._callbacks.clear()
        for callback in callbacks:
            _run(callback)
        return True

    def commit(self) -> None:
        """RequestCancelled if cancelled; otherwise later cancel() calls do
        nothing, so a result being logged is never half-cancelled."""
        with self._lock:
            if self._state == _CANCELLED:
                raise RequestCancelled("the request was abandoned before it completed")
            self._state = _COMMITTED

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise RequestCancelled("the request was abandoned before it completed")

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Has callback() run when the request is cancelled, or at once if it
        already was; returns a function that unregisters it."""
        with self._lock:
            if self._state != _CANCELLED:
                key = next(self._keys)
                if self._state is None:
                    self._callbacks[key] = callback
                return lambda: self._unregister(key)
        _run(callback)
        return lambda: None

    def _unregister(self, key: int) -> None:
        with self._lock:
            self._callbacks.pop(key, None)


def _run(callback: Callable[[], None]) -> None:
    try:
        callback()
    except Exception:  # a cancellation never fails, whatever a callback does
        logger.warning("a cancellation callback failed", exc_info=True)


def shut(sock: Optional[socket.socket]) -> None:
    """Shuts sock both ways, waking a thread blocked on it; the thread that
    owns the socket still closes it."""
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # already closed or reset: there's nothing left to stop


def cancellable_transport(token: CancelToken, timeout_s: float):
    """An LLMClient transport (url, body, headers) -> (status, body,
    headers) for the model host, like LLMClient's default one (any status
    is returned, socket waits time out after timeout_s), except that
    cancelling token shuts its connection: the request in flight then
    raises RequestCancelled, and the host sees its client gone. A request
    the token cancelled before it started is never sent."""

    def transport(url: str, body: bytes, headers: dict) -> tuple:
        token.raise_if_cancelled()
        parts = urllib.parse.urlsplit(url)
        https = parts.scheme == "https"
        connection_class = http.client.HTTPSConnection if https else http.client.HTTPConnection
        connection = connection_class(parts.hostname, parts.port, timeout=timeout_s)
        try:
            connection.connect()
            # The socket itself, not connection.sock: getresponse() hands it to
            # the response and sets connection.sock to None once the answer
            # says "Connection: close" (the host's always does), and a cancel
            # during the body read must still reach it (P4-S3 review #1).
            sock = connection.sock
            unregister = token.on_cancel(lambda: shut(sock))
            try:
                target = urllib.parse.urlunsplit(("", "", parts.path or "/", parts.query, ""))
                connection.request("POST", target, body=body, headers=headers)
                response = connection.getresponse()
                return response.status, response.read(), dict(response.getheaders())
            except (OSError, http.client.HTTPException) as exc:
                if token.cancelled:  # the error is the shut socket
                    raise RequestCancelled("the request was abandoned in flight") from exc
                raise
            finally:
                unregister()
        finally:
            connection.close()

    return transport


async def run_cancellable(token: CancelToken, func, *args):
    """func(*args) in a worker thread (asyncio.to_thread), whose request
    token cancels. If the awaiting task is cancelled (its client went
    away), token is cancelled and the thread is waited for before
    CancelledError propagates. The cancel aborts the thread's request in
    flight, so the wait is short, and afterwards the abandoned turn holds
    neither an executor thread nor a model-host request. A further cancel
    during that wait doesn't cut it short (P4-S3 review #4). A turn that had
    already committed completes and is logged, though it isn't delivered,
    and the log says which happened (review #6)."""
    work = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        token.cancel()
        if token.cancelled:
            logger.info("the client went away: cancelled its turn")
        else:
            logger.info("the client went away after its turn committed: it completes undelivered")
        while not work.done():
            try:
                await asyncio.wait({work})
            except asyncio.CancelledError:
                continue  # the thread is ending (its request is shut): wait it out
        work.exception()  # the abandoned turn's outcome is dropped, but retrieved
        raise
