# component: p4_security_test_suite
# role: acs_t03_guardian_test_support
# consumes: guardian/acs_guardian, guardian/shared/acs (builders, signing)
# produces: test helpers
# db_role: none

"""Shared helpers for the F16-T03 Guardian tests: a fixed clock, test keys,
a session-to-key binding, request builders that sign with T02, and a
Guardian factory. All offline and synthetic; the test IKM is not a real key."""

import json
from datetime import datetime, timedelta, timezone

from guardian.acs_guardian.config import GuardianConfig
from guardian.acs_guardian.core import GuardianCore
from guardian.shared.acs.builders import build_request
from guardian.shared.acs.signing import sign_request

NOW = datetime(2026, 10, 17, 12, 0, 0, tzinfo=timezone.utc)
KEYS = {"k1": bytes(range(32)), "k2": bytes(range(1, 33))}
SESSION = "01234567-89ab-4def-8123-456789abcdef"
SESSION_2 = "11111111-2222-4333-8444-555555555555"
BOUND = {SESSION: "k1", SESSION_2: "k2"}
SENTINEL = "key-store-sentinel-t03"
METHODS = ["steps/userMessage", "steps/agentResponse", "system/ping"]
EVALUATED = frozenset({"steps/userMessage", "steps/agentResponse"})


def client_hello(**overrides) -> dict:
    hello = {"acs_versions_supported": ["0.1.0"], "methods_implemented": list(METHODS),
             "transports_supported": ["http"], "provenance_producer": "deterministic"}
    hello.update(overrides)
    return hello


def config(**overrides) -> GuardianConfig:
    arguments = {"policy_requires_provenance": False, "methods_evaluated": EVALUATED,
                 "timeout_default_ms": 2_000, **overrides}
    return GuardianConfig(**arguments)


def guardian(*, resolver=None, binding=None, handler=None, clock=None, **overrides):
    return GuardianCore(config(**overrides), resolver=resolver or KEYS.__getitem__,
                        binding=binding or BOUND.__getitem__, hook_handler=handler,
                        clock=clock or (lambda: NOW))


def request(method="steps/userMessage", *, session=SESSION, payload=None, key_id="k1",
            ikm=None, signed=True, timestamp=None, request_id=None, envelope_id=1,
            change=None) -> dict:
    """A request built and (by default) signed with T02. `change` edits the
    unsigned envelope before signing; edit after signing to tamper."""
    envelope = build_request(envelope_id=envelope_id, method=method, session_id=session,
                             agent_id="hera-test-agent",
                             payload={"text": "hello"} if payload is None else payload,
                             request_id=request_id, timestamp=timestamp or NOW)
    if change:
        change(envelope)
    if not signed:
        return envelope
    return sign_request(envelope, key_id=key_id, ikm=ikm or KEYS[key_id])


def hello_request(*, session=SESSION, key_id="k1", hello=None, **kwargs) -> dict:
    return request("handshake/hello", session=session, key_id=key_id,
                   payload=client_hello() if hello is None else hello, **kwargs)


def raw(envelope) -> bytes:
    return json.dumps(envelope).encode("utf-8")


def send(core, envelope) -> dict:
    """Send through the bytes interface and decode the reply."""
    return json.loads(core.handle(raw(envelope)).decode("utf-8"))


def established(**kwargs):
    """A Guardian with SESSION (and SESSION_2) handshaken."""
    core = guardian(**kwargs)
    assert "result" in send(core, hello_request())
    assert "result" in send(core, hello_request(session=SESSION_2, key_id="k2"))
    return core


def code(reply: dict) -> int:
    assert set(reply) == {"jsonrpc", "id", "error"}
    return reply["error"]["code"]


def offset(ms: int) -> datetime:
    return NOW + timedelta(milliseconds=ms)
