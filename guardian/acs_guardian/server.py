# component: acs_guardian
# role: acs_guardian_http_transport_adapter
# consumes: guardian/acs_guardian/core.py
# produces: make_server, GuardianHttpServer, RateLimiter, HTTP_BINDING
# db_role: none

"""The Guardian's HTTP adapter (AD-2: `http` on 127.0.0.1, behind the
transport-neutral `GuardianCore.handle(bytes) -> bytes`; F16-T03 remainder).

**HERA's HTTP binding** (U-5: v0.1 names the transport but specifies no
binding, so HERA defines and declares this one):
- `POST /acs/v0.1`, `Content-Type: application/json`, a `Content-Length`
  no larger than the core's byte cap, one JSON-RPC request per body;
- the answer is `200` with `Content-Type: application/json` and the core's
  bytes, for every JSON-RPC answer (results and errors alike);
- the HTTP layer's own refusals carry no JSON-RPC body: 404 (another path),
  405 (another method), 411 (no length), 413 (too large), 415 (another
  content type), 429 (rate limited); a client treats each as a transport
  failure, so a decision failure (deny, §6.4);
- no keep-alive (`Connection: close`; §16 lists connection reuse for v0.2).

`make_server` binds 127.0.0.1 and nothing else (AD-2 constraint 1): any other
host is refused, never replaced. The adapter logs no request line or body.
The rate limiter (a token bucket over the whole server) bounds work; the
core and policy never see HTTP (constraint 7)."""

import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logger = logging.getLogger(__name__)
LOOPBACK = "127.0.0.1"
PATH = "/acs/v0.1"
HTTP_BINDING = {"method": "POST", "path": PATH, "content_type": "application/json"}


class RateLimiter:
    def __init__(self, per_second: int, *, burst: int | None = None):
        self._rate = float(per_second)
        self._capacity = float(burst or per_second)
        self._tokens = self._capacity
        self._stamp = time.monotonic()
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            now = time.monotonic()
            self._tokens = min(self._capacity, self._tokens + (now - self._stamp) * self._rate)
            self._stamp = now
            if self._tokens < 1:
                return False
            self._tokens -= 1
            return True


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "GuardianHttpServer"

    def log_message(self, *args):  # never log request lines or bodies
        pass

    def _status(self, code: int) -> None:
        length = self.headers.get("Content-Length") or ""
        if length.isdigit() and int(length) <= self.server.max_body:
            self.rfile.read(int(length))  # unread data at close would reset the connection
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def do_POST(self):
        if self.path != PATH:
            return self._status(404)
        media = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if media != "application/json":
            return self._status(415)
        length = self.headers.get("Content-Length")
        if length is None or not length.isdigit():
            return self._status(411)
        if int(length) > self.server.max_body:
            return self._status(413)
        if not self.server.limiter.take():
            return self._status(429)
        body = self.rfile.read(int(length))
        answer = self.server.core.handle(body)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(answer)
        self.close_connection = True

    def _not_allowed(self):
        self._status(405)

    do_GET = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _not_allowed


class GuardianHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    # POSIX SO_REUSEADDR only skips TIME_WAIT on restart; on Windows it would let
    # another process bind the same port beside a live Guardian, so it's off there.
    allow_reuse_address = os.name == "posix"


def make_server(core, *, port: int, max_body: int, requests_per_second: int,
                host: str = LOOPBACK) -> GuardianHttpServer:
    if host != LOOPBACK:
        raise ValueError("the Guardian binds 127.0.0.1 only (AD-2)")
    server = GuardianHttpServer((LOOPBACK, port), _Handler)
    server.core = core
    server.max_body = max_body
    server.limiter = RateLimiter(requests_per_second)
    return server
