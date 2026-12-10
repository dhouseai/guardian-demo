# component: p4_security_test_suite
# role: acs_t03_handshake_tests
# consumes: guardian/acs_guardian, guardian/shared/acs (schemas, signing)
# produces: pytest_results
# db_role: none

"""F16-T03: handshake/hello (C-02, C-03, C-05, C-10; FC2 server side).
AD-10 option (b): the ServerHello is the payload of a signed allow AcsResult
whose request_id is the ClientHello request's, validated against the pinned
v0.1.0 handshake.json#/$defs/ServerHello."""

import pytest

from guardian.acs_guardian.config import GuardianConfig
from guardian.shared.acs.envelope import check_envelope
from guardian.shared.acs.schemas import definition_validator
from guardian.shared.acs.signing import verify_response
from tests.unit.acs_guardian.conftest import (
    KEYS,
    SESSION,
    SESSION_2,
    client_hello,
    code,
    guardian,
    hello_request,
    request,
    send,
)

SENTINEL_TEXT = "signing-key-store-detail"


def test_server_hello_is_a_signed_allow_result_bound_to_the_request():
    envelope = hello_request(request_id="0F8E2D9C-3B4A-4C5D-8E6F-7A8B9C0D1E2F", envelope_id="h1")
    reply = send(guardian(), envelope)
    check_envelope(reply, "response")
    result = reply["result"]
    assert reply["id"] == "h1"
    assert result["type"] == "final" and result["decision"] == "allow"
    assert result["acs_version"] == "0.1.0"
    assert result["request_id"] == envelope["params"]["request_id"].lower()
    verification = verify_response(reply, session_id=SESSION, resolver=KEYS.__getitem__)
    assert verification.verified and verification.key_id == "k1"
    assert definition_validator("handshake.json", "ServerHello").is_valid(result["payload"])


def test_server_hello_carries_the_required_set_and_hera_postures():
    hello = send(guardian(), hello_request())["result"]["payload"]
    assert hello == {
        "negotiated_version": "0.1.0",
        "methods_evaluated": ["steps/userMessage", "steps/agentResponse"],
        "selected_transport": "http",
        "signature_algorithms_supported": ["HMAC-SHA256"],
        "timeout_config": {"default_ms": 2_000},
        "skew_window_ms": 300_000,
        "on_decision_failure": "deny",
        "policy_requires_provenance": False,
    }


def test_methods_evaluated_is_the_clients_methods_the_guardian_evaluates():
    methods = ["steps/agentResponse", "steps/toolCallRequest", "steps/agentResponse"]
    reply = send(guardian(), hello_request(hello=client_hello(methods_implemented=methods)))
    assert reply["result"]["payload"]["methods_evaluated"] == ["steps/agentResponse"]


def test_a_tampered_server_hello_no_longer_verifies():
    reply = send(guardian(), hello_request())
    reply["result"]["payload"]["on_decision_failure"] = "proceed"
    assert not verify_response(reply, session_id=SESSION, resolver=KEYS.__getitem__).verified
    reply = send(guardian(), hello_request())
    assert not verify_response(reply, session_id=SESSION_2, resolver=KEYS.__getitem__).verified


@pytest.mark.parametrize("hello,envelope_version", [
    (client_hello(acs_versions_supported=["0.1.3"]), "0.1.0"),
    (client_hello(acs_versions_supported=["1.0.0", "0.2.0"]), "0.1.0"),
    (client_hello(acs_versions_supported=["0.1.0"]), "0.1.3"),
], ids=["only-0.1.3", "other-majors", "envelope-0.1.3"])
def test_version_mismatch_is_unsupported_version(hello, envelope_version):
    core = guardian()
    envelope = hello_request(hello=hello,
                             change=lambda e: e["params"].update(acs_version=envelope_version))
    reply = send(core, envelope)
    assert code(reply) == -32001 and reply["id"] == 1
    assert reply["error"] == {"code": -32001, "message": "UNSUPPORTED_VERSION",
                              "data": {"supported_versions": ["0.1.0"]}}
    assert code(send(core, request())) == -32003  # refused: no session


def test_a_list_containing_0_1_0_negotiates_0_1_0():
    hello = client_hello(acs_versions_supported=["0.1.3", "0.1.0"])
    reply = send(guardian(), hello_request(hello=hello))
    assert reply["result"]["payload"]["negotiated_version"] == "0.1.0"


def test_transport_the_guardian_does_not_run_is_session_refused():
    core = guardian()
    reply = send(core, hello_request(hello=client_hello(transports_supported=["stdio"])))
    assert reply["error"] == {"code": -32000, "message": "SESSION_REFUSED"}
    assert code(send(core, request())) == -32003


def test_provenance_required_refuses_a_none_producer():
    core = guardian(policy_requires_provenance=True)
    reply = send(core, hello_request(hello=client_hello(provenance_producer="none")))
    assert reply["error"] == {"code": -32002, "message": "PROVENANCE_REQUIRED"}
    assert code(send(core, request())) == -32003


@pytest.mark.parametrize("requires,producer", [(True, "deterministic"), (False, "none")])
def test_provenance_accepted_otherwise(requires, producer):
    core = guardian(policy_requires_provenance=requires)
    reply = send(core, hello_request(hello=client_hello(provenance_producer=producer)))
    assert reply["result"]["payload"]["policy_requires_provenance"] is requires


@pytest.mark.parametrize("hello", [
    {"acs_versions_supported": ["0.1.0"], "methods_implemented": [],
     "transports_supported": ["http"]},
    client_hello(acs_versions_supported=[]),
    client_hello(acs_versions_supported=["v0.1"]),
    client_hello(transports_supported=["grpc"]),
    client_hello(provenance_producer="llm"),
    client_hello(methods_implemented=["custom/x"]),
], ids=["no-producer", "no-versions", "bad-version", "bad-transport", "bad-producer",
        "bad-method"])
def test_invalid_client_hello_is_invalid_params(hello):
    assert code(send(guardian(), hello_request(hello=hello))) == -32602


def test_unknown_client_hello_members_are_ignored():
    hello = client_hello(x_future={"a": 1}, max_payload_size_bytes=4096)
    assert send(guardian(), hello_request(hello=hello))["result"]["decision"] == "allow"


def test_handshake_needs_a_signature_and_the_bound_key():
    core = guardian()
    assert code(send(core, hello_request(signed=False))) == -32004
    assert code(send(core, hello_request(key_id="k2"))) == -32004  # SESSION is bound to k1
    assert code(send(core, request())) == -32003


def test_a_repeated_handshake_is_a_replay_and_a_new_one_is_refused():
    core = guardian()
    first = hello_request()
    assert "result" in send(core, first)
    assert send(core, first)["error"] == {"code": -32005, "message": "REPLAY_DETECTED"}
    assert code(send(core, hello_request())) == -32000  # renegotiation undefined in v0.1


def test_a_refused_handshake_can_be_retried():
    core = guardian(policy_requires_provenance=True)
    assert code(send(core, hello_request(hello=client_hello(provenance_producer="none")))) == \
        -32002
    assert "result" in send(core, hello_request())


def test_a_server_side_signing_fault_is_internal_and_creates_no_session():
    calls = []
    failing = [True]

    def resolver(key_id):  # verification succeeds; the signing lookup fails
        calls.append(key_id)
        if failing[0] and len(calls) % 2 == 0:
            raise RuntimeError(SENTINEL_TEXT)
        return KEYS[key_id]

    core = guardian(resolver=resolver)
    reply = send(core, hello_request())
    assert reply["error"] == {"code": -32603, "message": "Internal error"}
    assert SENTINEL_TEXT not in str(reply)
    failing[0] = False
    assert "result" in send(core, hello_request())  # the session wasn't established


@pytest.mark.parametrize("overrides", [
    {"policy_requires_provenance": 1},
    {"methods_evaluated": {"steps/userMessage"}},
    {"methods_evaluated": frozenset({""})},
    {"timeout_default_ms": 0},
    {"selected_transport": "grpc"},
    {"skew_window_ms": -1},
    {"max_request_bytes": True},
    {"max_requests_per_session": 0},
], ids=lambda overrides: next(iter(overrides)))
def test_config_refuses_bad_values(overrides):
    arguments = {"policy_requires_provenance": False, "methods_evaluated": frozenset(),
                 "timeout_default_ms": 1, **overrides}
    with pytest.raises(ValueError):
        GuardianConfig(**arguments)


def test_config_has_no_default_for_undecided_values():
    with pytest.raises(TypeError):
        GuardianConfig(methods_evaluated=frozenset(), timeout_default_ms=1)
    with pytest.raises(TypeError):
        GuardianConfig(policy_requires_provenance=False, timeout_default_ms=1)
    with pytest.raises(TypeError):
        GuardianConfig(policy_requires_provenance=False, methods_evaluated=frozenset())
