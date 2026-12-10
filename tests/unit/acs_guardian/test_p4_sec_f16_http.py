# component: p4_security_test_suite
# role: acs_f16_http_adapter_tests
# consumes: guardian/acs_guardian (server, __main__), guardian/shared/acs_client
# produces: pytest_results
# db_role: none (tmp stores only)

"""The Guardian's HTTP adapter (AD-2, U-5: HERA's declared binding) and its
process entry point: POST /acs/v0.1 on 127.0.0.1 only, the HTTP layer's own
refusals without a JSON-RPC body, a rate limit, no request logging, and the
real client working through it end to end."""

import http.client
import json
import subprocess
import sys
from pathlib import Path

import pytest

from guardian.acs_guardian.server import RateLimiter, make_server
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.classes import classify
from guardian.shared.acs_client.transport import HttpTransport
from tests.unit.acs_client.acs_support import make_guardian, opened, serve

REPO = Path(__file__).resolve().parents[3]


def _post(port, body=b"{}", *, path="/acs/v0.1", method="POST", headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body,
                           headers={"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        return response.status, response.read(), response.getheader("Connection")
    finally:
        connection.close()


def test_the_real_client_works_through_the_adapter(tmp_path):
    guardian = make_guardian(tmp_path)
    with serve(guardian.core) as port:
        channel, factory, turn = opened(guardian, transport=HttpTransport(port, "/acs/v0.1"))
        assert channel.ping() is True
        decision = channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1),
                                turn_id=turn)
    assert decision.decision == "allow" and decision.chain_hash == channel.head


@pytest.mark.parametrize("kwargs, status", [
    ({"path": "/other"}, 404),
    ({"method": "GET"}, 405),
    ({"method": "PUT"}, 405),
    ({"headers": {"Content-Type": "text/plain"}}, 415),
])
def test_http_level_refusals_carry_no_json_rpc_body(tmp_path, kwargs, status):
    guardian = make_guardian(tmp_path)
    with serve(guardian.core) as port:
        code, body, connection = _post(port, **kwargs)
    assert code == status and body == b"" and connection == "close"


def test_an_oversized_or_unlengthed_body_is_refused(tmp_path):
    guardian = make_guardian(tmp_path)
    server = make_server(guardian.core, port=0, max_body=64, requests_per_second=100)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _post(port, b"x" * 65)[0] == 413
        with __import__("socket").create_connection(("127.0.0.1", port)) as raw:
            raw.sendall(b"POST /acs/v0.1 HTTP/1.1\r\nHost: x\r\n"
                        b"Content-Type: application/json\r\n\r\n")
            assert b" 411 " in raw.recv(200)
    finally:
        server.shutdown()
        server.server_close()


def test_json_rpc_errors_are_200_and_batches_are_refused(tmp_path):
    guardian = make_guardian(tmp_path)
    with serve(guardian.core) as port:
        status, body, _ = _post(port, b"[1, 2]")
        assert status == 200 and json.loads(body)["error"]["code"] == -32600
        status, body, _ = _post(port, b"{not json")
        assert status == 200 and json.loads(body)["error"]["code"] == -32700


def test_the_rate_limit_refuses_with_429(tmp_path):
    limiter = RateLimiter(2, burst=2)
    assert [limiter.take() for _ in range(3)] == [True, True, False]
    guardian = make_guardian(tmp_path)
    server = make_server(guardian.core, port=0, max_body=1024, requests_per_second=1)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        statuses = [_post(port, b"{}")[0] for _ in range(3)]
    finally:
        server.shutdown()
        server.server_close()
    assert statuses[0] == 200 and 429 in statuses


def test_the_guardian_process_starts_on_loopback_and_refuses_otherwise(tmp_path):
    guardian = make_guardian(tmp_path / "g")
    guardian.store.close()
    base = [sys.executable, "-m", "guardian.acs_guardian", "serve", "--store",
            str(tmp_path / "store"), "--keyring", str(guardian.keyring_path), "--trace",
            str(tmp_path / "trace.jsonl")]
    refused = subprocess.run([*base, "--host", "0.0.0.0", "--port", "0"], cwd=REPO,
                             capture_output=True, text=True, timeout=60)
    assert refused.returncode == 2 and "127.0.0.1 only" in refused.stderr
    process = subprocess.Popen([*base, "--port", "0"], cwd=REPO, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        ready = json.loads(process.stdout.readline())
        assert ready["ready"].startswith("http://127.0.0.1:")
    finally:
        process.terminate()
        process.wait(timeout=30)
