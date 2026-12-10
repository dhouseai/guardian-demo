# component: shared_acs_client
# role: acs_client_http_transport
# consumes: guardian/shared/request_cancel.py
# produces: HttpTransport, TransportFailure, TransportTimeout, MAX_RESPONSE_BYTES
# db_role: none

"""The client's transport (AD-2: `http` to 127.0.0.1, behind the transport-
neutral `exchange(bytes) -> bytes`; HERA's HTTP binding in
guardian/acs_guardian/server.py).

One request per connection. **A total deadline**, not only per-operation
socket timeouts (decomposition §I.3 row 6: `cancellable_transport`'s
timeout is per operation, so a slow-drip responder could outlast it): a
watchdog timer shuts the socket when the request's whole timeout has passed,
whatever stage it's in, and the request raises TransportTimeout. **The
turn's CancelToken** (P4-S3; FC14) shuts it too, and the request raises
RequestCancelled: the pending step doesn't run and the turn logs nothing.

Anything but `200`, `Content-Type: application/json` and a body within
`MAX_RESPONSE_BYTES` is TransportFailure; so are a refused connection, a
reset and a truncated body. The caller treats every one as a decision
failure (deny, §6.4). Nothing here retries."""

import http.client
import threading
from typing import Optional

from guardian.shared.request_cancel import CancelToken, RequestCancelled, shut

MAX_RESPONSE_BYTES = 1 << 20
LOOPBACK = "127.0.0.1"


class TransportFailure(Exception):
    """No usable answer arrived (the reason is a fixed code)."""


class TransportTimeout(TransportFailure):
    pass


class HttpTransport:
    def __init__(self, port: int, path: str):
        self._port = port
        self._path = path

    def exchange(self, body: bytes, *, timeout_s: float,
                 cancel: Optional[CancelToken] = None) -> bytes:
        if cancel is not None:
            cancel.raise_if_cancelled()
        if timeout_s <= 0:
            raise TransportTimeout("budget_exhausted")
        expired = threading.Event()
        connection = http.client.HTTPConnection(LOOPBACK, self._port, timeout=timeout_s)
        holder: dict = {}

        def expire():
            expired.set()
            shut(holder.get("sock"))
        watchdog = threading.Timer(timeout_s, expire)
        watchdog.daemon = True
        unregisters = []
        watchdog.start()
        try:
            connection.connect()
            holder["sock"] = connection.sock
            if expired.is_set():
                shut(connection.sock)
            if cancel is not None:
                unregisters.append(cancel.on_cancel(lambda: shut(holder.get("sock"))))
            connection.request("POST", self._path, body=body,
                               headers={"Content-Type": "application/json",
                                        "Connection": "close"})
            response = connection.getresponse()
            data = response.read(MAX_RESPONSE_BYTES + 1)
            status = response.status
            media = (response.getheader("Content-Type") or "").split(";")[0].strip().lower()
        except (OSError, http.client.HTTPException) as exc:
            if cancel is not None and cancel.cancelled:
                raise RequestCancelled("the turn was abandoned during a Guardian call") from exc
            if expired.is_set() or isinstance(exc, TimeoutError):  # watchdog or socket timeout
                raise TransportTimeout("decision_timeout") from None
            raise TransportFailure("transport_failure") from None
        finally:
            watchdog.cancel()
            for unregister in unregisters:
                unregister()
            connection.close()
        if cancel is not None and cancel.cancelled:
            raise RequestCancelled("the turn was abandoned during a Guardian call")
        if expired.is_set():
            raise TransportTimeout("decision_timeout")
        if status != 200 or media != "application/json" or len(data) > MAX_RESPONSE_BYTES:
            raise TransportFailure(f"http_{status}" if status != 200 else "bad_response_framing")
        return data
