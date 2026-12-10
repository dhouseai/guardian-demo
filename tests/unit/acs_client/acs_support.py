# component: p4_security_test_suite
# role: acs_f16_test_support
# consumes: guardian/acs_guardian, guardian/shared/acs, guardian/shared/acs_client
# produces: test helpers (guardians, transports, fault servers, decision overrides)
# db_role: sqlite_wal_append_only (tmp stores only)

"""Helpers for the P4-SEC F16 tests. Everything synthetic: keyrings come
from keygen into tmp directories (outside the repository), tenants and users
are invented, nothing touches a real store.

- `make_guardian`: HERA's Guardian from the deployed assembly (real core,
  engine, chain store, binding, keyring), in process.
- `InProcessTransport`: the client's transport interface over
  `GuardianCore.handle`, so the real client talks to the real Guardian
  without HTTP (the HTTP adapter has its own tests and the session Guardian
  in tests/conftest.py).
- `serve`: the real HTTP adapter on an ephemeral 127.0.0.1 port.
- Fault stand-ins on 127.0.0.1 for decision failures: `black_hole` (accepts,
  never answers: FC3), `responder(body)` (answers fixed bytes: FC5, FC6,
  FC8), `drip` (answers one byte at a time, slower than any budget).
- `Override`: wraps the engine's hook handler to turn one method's decision
  into deny, defer, ask or modify, or to raise; the Guardian still parses,
  verifies, admits, chains and signs, so only the verdict is the test's."""

import contextlib
import socket
import threading
import time
from pathlib import Path

from guardian.acs_guardian.assembly import DeploymentConfig, build_guardian
from guardian.acs_guardian.bundle import BundleConfig
from guardian.acs_guardian.server import PATH, make_server
from guardian.shared.acs.builders import build_response
from guardian.shared.acs.keygen import init_keyring
from guardian.shared.acs.keyring import Keyring
from guardian.shared.acs_client.audit import AuditLog
from guardian.shared.acs_client.budget import TurnBudget
from guardian.shared.acs_client.channel import GuardedSession
from guardian.shared.acs_client.payloads import user_context

TENANT, USER, HERA_SESSION = "tenant-f16", "user-f16", "session-f16"


class InProcessTransport:
    def __init__(self, core):
        self.core = core
        self.sent = []

    def exchange(self, body: bytes, *, timeout_s: float, cancel=None) -> bytes:
        if cancel is not None:
            cancel.raise_if_cancelled()
        self.sent.append(body)
        return self.core.handle(body)


def make_guardian(root: Path, *, bundle: BundleConfig | None = None, keyring_path=None,
                  timeout_ms: int = 2_000, clock=None, max_sessions: int = 100):
    root.mkdir(parents=True, exist_ok=True)
    keyring_path = keyring_path or root / "keyring.json"
    if not keyring_path.exists():
        init_keyring(keyring_path)
    kwargs = {} if clock is None else {"clock": clock}
    guardian = build_guardian(DeploymentConfig(
        store_dir=root / "store", keyring_path=keyring_path, trace_path=root / "trace.jsonl",
        timeout_default_ms=timeout_ms, bundle=bundle or BundleConfig(),
        max_sessions=max_sessions), keyring=Keyring(keyring_path), **kwargs)
    guardian.keyring_path = keyring_path
    guardian.root = root
    return guardian


def session(guardian, *, transport=None, tenant=TENANT, user=USER, authenticated=True,
            budget_ms=10_000, request_ms=2_000, cancel=None, keyring=None, audit=None):
    return GuardedSession(
        transport=transport or InProcessTransport(guardian.core),
        keyring=keyring or Keyring(guardian.keyring_path), tenant_id=tenant,
        user_context=user_context(user, authenticated),
        audit=audit or AuditLog(guardian.root / "audit"),
        budget=TurnBudget(budget_ms, request_ms), cancel=cancel, agent_id="hera-query-api")


@contextlib.contextmanager
def serve(core):
    server = make_server(core, port=0, max_body=1 << 20, requests_per_second=10_000)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05},
                              daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def url(port: int) -> str:
    return f"http://127.0.0.1:{port}{PATH}"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextlib.contextmanager
def _listener(handle):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    stop = threading.Event()
    held = []

    def loop():
        listener.settimeout(0.05)
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except OSError:
                continue
            held.append(connection)
            threading.Thread(target=handle, args=(connection, stop), daemon=True).start()
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        stop.set()
        thread.join(1)
        for connection in held:
            connection.close()
        listener.close()


def _read_request(connection) -> None:
    connection.settimeout(2)
    data = b""
    with contextlib.suppress(OSError):
        while b"\r\n\r\n" not in data:
            chunk = connection.recv(65536)
            if not chunk:
                return
            data += chunk
        head, _, rest = data.partition(b"\r\n\r\n")
        length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n")
                       if line.lower().startswith(b"content-length")), 0)
        while len(rest) < length:
            chunk = connection.recv(65536)
            if not chunk:
                return
            rest += chunk


def black_hole():
    """Accepts and reads, never answers (a silent Guardian)."""
    def handle(connection, stop):
        _read_request(connection)
        stop.wait(30)
    return _listener(handle)


def responder(body: bytes, *, status: int = 200, content_type: str = "application/json"):
    def handle(connection, stop):
        _read_request(connection)
        head = (f"HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
        with contextlib.suppress(OSError):
            connection.sendall(head + body)
            connection.close()
    return _listener(handle)


def drip(body: bytes, *, interval: float = 0.2):
    """Answers a valid head, then the body one byte per interval."""
    def handle(connection, stop):
        _read_request(connection)
        head = (f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
        with contextlib.suppress(OSError):
            connection.sendall(head)
            for byte in body:
                if stop.is_set():
                    return
                connection.sendall(bytes([byte]))
                time.sleep(interval)
    return _listener(handle)


def opened(guardian, *, tenant=TENANT, user=USER, hera_session=HERA_SESSION,
           authenticated=True, worker=None, tools=("text_search", "summarize"), **kwargs):
    """A session through handshake, sessionStart, agbom/snapshot and turnStart,
    via the real client. Returns (channel, provenance factory, turn_id).
    `worker`: None, or a callable taking the session's ProvenanceFactory."""
    from guardian.shared.acs_client import payloads
    from guardian.shared.acs_client.agbom import build_agbom
    from guardian.shared.acs_client.classes import classify
    from guardian.shared.acs_client.provenance import ProvenanceFactory
    channel = session(guardian, tenant=tenant, user=user, authenticated=authenticated, **kwargs)
    factory = ProvenanceFactory()
    channel.handshake()
    caps = payloads.intent_capabilities(tenant_id=tenant, user_id=user,
                                        hera_session_id=hera_session,
                                        authenticated=authenticated, permitted_tools=tools,
                                        worker=worker is not None, replay=False)
    assert channel.step(classify("session.start"), payloads.session_start(
        user_id=user, tenant_id=tenant, hera_session_id=hera_session,
        authenticated=authenticated, capabilities=caps,
        parser_provenance=factory.new("user_input", "hera:jwt-capability-scope"))
    ).decision == "allow"
    if callable(worker):  # built with the session's own factory: provenance ids stay unique
        worker = worker(factory)
    document = build_agbom(agent_id="hera-query-api", authenticated=authenticated,
                           worker=worker, factory=factory, generated_at="2026-10-20T00:00:00Z")
    assert channel.step(classify("agbom.snapshot"), {"agbom": document}).decision == "allow"
    turn = "turn-1"
    assert channel.step(classify("turn.start"), payloads.turn_start(turn),
                        turn_id=turn).decision == "allow"
    return channel, factory, turn


def worker_component(factory, digest="a" * 64):
    from guardian.shared.acs_client.agbom import worker_component as build
    return build(key="ornith-test", digest=digest, context_window=8192,
                 endpoint="http://127.0.0.1:8090", factory=factory)


class Override:
    """Replace the verdict for `method` (its `nth` occurrence, 1-based, or
    every one when nth is None); the Guardian does everything else."""

    def __init__(self, guardian, method: str, verdict: str, *, nth=None, raise_error=None,
                 extra=None):
        self.engine, self.method, self.verdict, self.nth = guardian.engine, method, verdict, nth
        self.raise_error, self.extra, self.seen = raise_error, extra or {}, 0
        guardian.core._hook_handler = self

    def __call__(self, accepted):
        response = self.engine.handle(accepted)
        if accepted.request.validated["method"] != self.method:
            return response
        self.seen += 1
        if self.nth is not None and self.seen != self.nth:
            return response
        if self.raise_error is not None:
            raise self.raise_error
        result = response["result"]
        extra = {"chain_hash": result["chain_hash"], **self.extra}
        return build_response(envelope_id=response["id"], request_id=result["request_id"],
                              decision=self.verdict, reasoning="test verdict", extra=extra)
