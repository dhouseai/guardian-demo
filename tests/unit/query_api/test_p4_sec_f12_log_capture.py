# component: p4_security_test_suite
# role: secrets_never_logged_gate
# consumes: guardian/auth_api/service.py, guardian/query_api/service.py,
#           guardian/shared/query_pipeline.py,
#           guardian/shared/acs_client (through the guarded turn)
# produces: pytest_results
# db_role: none

"""P4-SEC F12 (Low/Info): no repository-wide test checked that secrets
never reach the logs. These turn every logger up to DEBUG, capture every
record (including query_api's own, which doesn't propagate) and the
process's stdout/stderr, drive the authentication and query paths, and
assert that no secret appears:

- auth: the password (registration, a duplicate registration, a wrong and
  a right login), the access token, the refresh token, the JWT private key;
- query: the access token sent as a header and as ?token=, an invalid
  token, the ACS keyring's key material (each guarded turn's handshake).
  The worker's hidden reasoning case ran the real ModelHost and went with
  the model host's server half (D-0).

A positive control proves the capture sees a non-propagating logger and an
exception's traceback, so an absence means something. Synthetic secrets."""

import json
import logging
from pathlib import Path

import pytest

from tests.unit.query_api import test_p4_sec_f10b_anonymous_storage as f10b

env = f10b.env  # query_api + auth_api on one tmp long-term root
PASSWORD = f10b.PASSWORD  # the env's registration password
WRONG_PASSWORD = "SEC-CANARY-wrong-password-91b2"


# The test's own HTTP client: its request log line prints the URL, so a
# ?token= query string appears there. That is F10 (query-string tokens reach
# request logs; accepted with a follow-up), on the client side, not HERA's.
CLIENT_SIDE = ("httpx", "httpcore")


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.texts = []

    def emit(self, record):
        if record.name.split(".")[0] in CLIENT_SIDE:
            return
        text = record.getMessage()
        if record.exc_info:
            text += logging.Formatter().formatException(record.exc_info)
        self.texts.append(text)


@pytest.fixture
def logs(capfd):
    """Every log record at any level, from every logger, plus stdout/stderr.
    Call it to get all the text captured so far."""
    capture = Capture()
    loggers = [logging.getLogger()] + [
        lg for lg in logging.root.manager.loggerDict.values() if isinstance(lg, logging.Logger)
    ]
    levels = {lg: lg.level for lg in loggers}
    for lg in loggers:
        lg.addHandler(capture)
        lg.setLevel(logging.DEBUG)

    def text():
        out, err = capfd.readouterr()
        text.seen += out + err
        return "\n".join(capture.texts) + text.seen

    text.seen = ""
    yield text
    for lg in loggers:
        lg.removeHandler(capture)
        lg.setLevel(levels[lg])


def assert_absent(text, secrets):
    for name, secret in secrets.items():
        assert secret and secret not in text, f"{name} reached the logs"


def test_the_capture_sees_a_non_propagating_logger_and_a_traceback(logs):
    query_api = logging.getLogger("query_api")
    assert query_api.propagate is False
    query_api.debug("CONTROL-debug-line")
    try:
        raise RuntimeError("CONTROL-traceback")
    except RuntimeError:
        logging.getLogger("anything").exception("failed")
    text = logs()
    assert "CONTROL-debug-line" in text and "CONTROL-traceback" in text


def test_the_auth_path_logs_no_password_token_or_key(env, logs):
    email = "f12-user@example.com"
    assert env.register(email).status_code == 201
    env.register(email)  # a duplicate: refused
    env.auth.post("/auth/token", json={"email": email, "password": WRONG_PASSWORD})  # 401
    login = env.auth.post("/auth/token", json={"email": email, "password": PASSWORD})
    assert login.status_code == 200
    access, refresh = login.json()["access_token"], login.cookies.get("refresh_token")
    refreshed = env.auth.post("/auth/refresh").json()["access_token"]
    env.auth.post("/auth/revoke", headers={"Authorization": f"Bearer {refreshed}"})

    text = logs()
    assert_absent(
        text,
        {
            "password": PASSWORD,
            "wrong password": WRONG_PASSWORD,
            "access token": access,
            "refreshed token": refreshed,
            "refresh token": refresh,
        },
    )
    assert "PRIVATE KEY" not in text


def test_the_query_path_logs_no_token_or_keyring_secret(env, logs, acs_guardian_env):
    env.register("f12-query@example.com")
    headers = env.headers("f12-query@example.com")
    token = headers["Authorization"][7:]
    body = {"query": "relativity", "session_id": "s-f12"}
    assert (
        env.query.post(
            "/query/stream", json=body, headers={**headers, "x-client-id": "f12-a"}
        ).status_code
        == 200
    )
    env.query.post(
        f"/query/stream?token={token}",
        json={**body, "session_id": "s-f12b"},
        headers={"x-client-id": "f12-b"},
    )
    invalid = token[:-6] + "AAAAAA"
    assert (
        env.query.post(
            "/query/stream",
            json=body,
            headers={"Authorization": f"Bearer {invalid}", "x-client-id": "f12-c"},
        ).status_code
        == 401
    )
    env.anonymous_turn(client="f12-d")

    keyring = json.loads(Path(acs_guardian_env.keyring_path).read_text(encoding="utf-8"))
    key_material = {f"keyring {k}": v for k, v in _strings(keyring) if len(v) >= 32}
    assert key_material  # the IKM is in there
    text = logs()
    assert_absent(text, {"access token": token, "invalid token": invalid, **key_material})


def _strings(value, key=""):
    """Every (key, string) pair in a JSON document."""
    if isinstance(value, str):
        yield key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v, key)
