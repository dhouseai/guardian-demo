# component: p4_security_test_suite
# role: acs_f16_t06_client_handshake_and_startup_tests
# consumes: guardian/shared/acs_client (channel, config, guard), guardian/acs_guardian
# produces: pytest_results
# db_role: none

"""F16-T06: the client's handshake and startup posture `refuse` (C-01, C-03,
C-06, C-07, C-08; AD-10 (b); the brief's settled rules: refuse an unsigned
or unverifiable ServerHello, a `proceed` posture, missing fail-closed
methods, an unexpected transport; FC1, FC2), and the strict out-of-band
configuration (AD-2 constraint 1; no silent fallback)."""

import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

from guardian.shared.acs.signing import sign_response
from guardian.shared.acs_client.config import load_client_config, parse_guardian_url
from guardian.shared.acs_client.errors import GuardConfigError, GuardUnavailable
from tests.unit.acs_client.acs_support import (
    InProcessTransport,
    free_port,
    make_guardian,
    responder,
    session,
    url,
)


class Rewriting(InProcessTransport):
    """The real Guardian's reply, with its ServerHello changed and re-signed:
    what a Guardian (or a key-holder) sending that ServerHello would send."""

    def __init__(self, guardian, change, *, sign="session", ikm=None):
        super().__init__(guardian.core)
        self.guardian, self.change, self.sign, self.ikm = guardian, change, sign, ikm

    def exchange(self, body, *, timeout_s, cancel=None):
        reply = json.loads(super().exchange(body, timeout_s=timeout_s, cancel=cancel))
        request = json.loads(body)
        if request["method"] != "handshake/hello" or "result" not in reply:
            return json.dumps(reply).encode()
        result = {k: v for k, v in reply["result"].items() if k != "signature"}
        self.change(result)
        reply["result"] = result
        if self.sign:
            key_id = request["params"]["signature"]["key_id"]
            ikm = self.ikm or self.guardian.keyring.resolve(key_id)
            reply = sign_response(reply, session_id=request["params"]["metadata"]["session_id"],
                                  key_id=key_id, ikm=ikm)
        return json.dumps(reply).encode()


def _refused(guardian, transport, reason):
    channel = session(guardian, transport=transport)
    with pytest.raises(GuardUnavailable) as caught:
        channel.handshake()
    assert caught.value.reason == f"startup_refused:{reason}"
    return channel


def test_a_valid_handshake_meets_every_client_rule(tmp_path):
    channel = session(make_guardian(tmp_path))
    hello = channel.handshake()
    assert hello["on_decision_failure"] == "deny" and hello["selected_transport"] == "http"
    assert {"acs-provenance", "acs-audit", "acs-trace", "acs-inspect-dynamic"} <= set(
        hello["profiles_accepted"]) and "acs-crypto" not in hello["profiles_accepted"]
    assert hello["trace_emission"]["ocsf_enabled"] is True
    assert "cyclonedx-1.6" in hello["agbom_serializations_supported"]


@pytest.mark.parametrize("change, reason", [
    (lambda r: r["payload"].pop("on_decision_failure"), "failure_posture_not_deny"),
    (lambda r: r["payload"].update(on_decision_failure="proceed"), "failure_posture_not_deny"),
    (lambda r: r["payload"].update(selected_transport="stdio"), "transport_mismatch"),
    (lambda r: r["payload"]["methods_evaluated"].remove("steps/memoryStore"),
     "methods_not_evaluated"),
    (lambda r: r["payload"]["profiles_accepted"].remove("acs-provenance"),
     "profiles_not_accepted"),
    (lambda r: r["payload"].update(negotiated_version="0.1.3"), "version_mismatch"),
    (lambda r: r.update(decision="deny", reasoning="no"), "server_hello_invalid"),
    (lambda r: r.pop("payload"), "server_hello_invalid"),
    (lambda r: r.update(request_id="11111111-2222-4333-8444-555555555555"),
     "response_mismatch"),
])
def test_a_server_hello_that_breaks_a_rule_refuses_the_session(tmp_path, change, reason):
    guardian = make_guardian(tmp_path)
    _refused(guardian, Rewriting(guardian, change), reason)


def test_an_unsigned_or_impostor_server_hello_is_refused(tmp_path):
    guardian = make_guardian(tmp_path)
    _refused(guardian, Rewriting(guardian, lambda r: None, sign=None), "unsigned_response")
    impostor = Rewriting(guardian, lambda r: None, ikm=bytes(range(32)))
    _refused(guardian, impostor, "bad_signature")


def test_a_guardian_refusal_is_a_decision_no_session_starts(tmp_path):
    guardian = make_guardian(tmp_path)
    config = guardian.core._config
    guardian.core._config = dataclasses.replace(
        config, profiles_accepted=config.profiles_accepted | {"acs-crypto"},
        profiles_required=config.profiles_required | {"acs-crypto"})
    channel = _refused(guardian, None, "guardian_error_-32000")
    assert guardian.store.session("tenant-f16", channel.session_id) is None


def test_an_unreachable_guardian_refuses_startup_and_records_it(tmp_path):
    from guardian.shared.acs_client.transport import HttpTransport
    guardian = make_guardian(tmp_path)
    channel = session(guardian, transport=HttpTransport(free_port(), "/acs/v0.1"))
    with pytest.raises(GuardUnavailable) as caught:  # refused (Linux) or ~2 s of retries (Windows)
        channel.handshake()
    assert caught.value.reason in ("startup_refused:transport_failure",
                                   "startup_refused:decision_timeout")
    record = json.loads(next((tmp_path / "audit").glob("*.jsonl")).read_text().splitlines()[-1])
    assert record["outcome"] == "refused_start" and record["session_id"] == channel.session_id


def test_an_error_without_a_server_hello_refuses_startup(tmp_path):
    from guardian.shared.acs_client.transport import HttpTransport
    body = b'{"error":{"code":-32001,"message":"UNSUPPORTED_VERSION"},"id":1,"jsonrpc":"2.0"}'
    with responder(body) as port:
        _refused(make_guardian(tmp_path), HttpTransport(port, "/acs/v0.1"),
                 "guardian_error_-32001")


@pytest.mark.parametrize("text", [
    "http://localhost:8095/acs/v0.1", "https://127.0.0.1:8095/acs/v0.1",
    "http://[::1]:8095/acs/v0.1", "http://0.0.0.0:8095/acs/v0.1",
    "http://127.0.0.1/acs/v0.1", "http://127.0.0.1:8095/acs", "http://127.0.0.1:8095/acs/v0.1/",
    "http://127.0.0.1:8095/acs/v0.1?x=1", "http://u:p@127.0.0.1:8095/acs/v0.1",
    "http://127.0.0.1:99999/acs/v0.1", "http://127.0.0.2:8095/acs/v0.1", "",
])
def test_any_other_guardian_url_is_refused(text):
    with pytest.raises(GuardConfigError):
        parse_guardian_url(text)


def test_the_only_accepted_url_form():
    assert parse_guardian_url("http://127.0.0.1:8095/acs/v0.1") == 8095


def test_missing_or_bad_client_configuration_is_refused(tmp_path):
    good = {"GUARDIAN_ACS_GUARDIAN_URL": url(8095),
            "GUARDIAN_ACS_KEYRING": str(tmp_path / "k.json"),
            "GUARDIAN_ACS_AUDIT_DIR": str(tmp_path / "audit")}
    assert load_client_config(good).port == 8095
    for name in good:
        with pytest.raises(GuardConfigError):
            load_client_config({k: v for k, v in good.items() if k != name})
    for name, value in (("GUARDIAN_ACS_KEYRING", "relative.json"),
                        ("GUARDIAN_ACS_TURN_BUDGET_MS", "0"),
                        ("GUARDIAN_ACS_REQUEST_TIMEOUT_MS", "-5")):
        with pytest.raises(GuardConfigError):
            load_client_config({**good, name: value})


@pytest.mark.no_acs_guardian
def test_query_api_refuses_to_start_misconfigured(monkeypatch):
    from guardian.query_api.service import app
    monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", "http://localhost:8095/acs/v0.1")
    with pytest.raises(GuardConfigError):
        with TestClient(app):
            pass


def test_query_api_starts_with_a_valid_configuration():
    from guardian.query_api.service import app
    with TestClient(app):  # the startup check passed: the context opened
        pass


def test_the_guardian_refuses_any_bind_but_loopback(tmp_path):
    from guardian.acs_guardian.__main__ import main
    from guardian.acs_guardian.assembly import DeploymentConfig
    from guardian.acs_guardian.server import make_server
    with pytest.raises(ValueError):
        DeploymentConfig(store_dir=tmp_path, keyring_path=tmp_path / "k", trace_path=None,
                         timeout_default_ms=1, host="0.0.0.0")
    with pytest.raises(ValueError):
        make_server(object(), port=0, max_body=1, requests_per_second=1, host="localhost")
    keyring = make_guardian(tmp_path / "g").keyring_path
    args = ["serve", "--store", str(tmp_path / "s"), "--keyring", str(keyring), "--trace",
            str(tmp_path / "t.jsonl")]
    assert main([*args, "--host", "0.0.0.0"]) == 2
    assert main([*args[:4], str(tmp_path / "missing.json"), *args[5:]]) == 2
