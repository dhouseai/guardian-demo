# component: acs_guardian
# role: acs_guardian_handshake_negotiation
# consumes: guardian/shared/acs (schemas, builders), GuardianConfig
# produces: check_client_hello, negotiate
# db_role: none

"""handshake/hello: ClientHello in, ServerHello out (F16-T03; C-02, C-03,
C-05, FC2 server side).

**Carriage, AD-10 option (b)** (the user's T03 brief, 2026-10-17): ACS v0.1.0
stays pinned. The ServerHello is the `payload` of a normal `AcsResult` with
`decision: "allow"`, signed like every other result (core.py), whose
`request_id` is the ClientHello request's. It is validated against the
pinned `handshake.json#/$defs/ServerHello`; nothing from v0.1.2 or v0.1.3 is
used. The ClientHello (the request's `payload`) is validated against
`handshake.json#/$defs/ClientHello` (`payload.schema`, -32602); unknown
members are ignored, as the schema and spec.md:71 require.

**Refusals, in this order** (each a decision with no session, spec.md:77):
1. Version (C-03): HERA speaks only 0.1.0, so the request's
   `params.acs_version` must be "0.1.0" and so must one of the client's
   `acs_versions_supported`. Otherwise `version.unsupported` (-32001) with
   `data.supported_versions` (§17.1). Selecting from the client's list keeps
   the negotiated version on the client's major version.
2. Transport: the Guardian's configured transport (AD-2: `http`) must be in
   the client's `transports_supported`, else `session.transport_not_supported`
   (-32000; §17.1 names no more specific code).
3. Provenance (C-05): if `policy_requires_provenance` and the client
   declares `provenance_producer: "none"`, `provenance.required` (-32002).

**The ServerHello** carries the required set (C-02): `negotiated_version`,
`methods_evaluated` (the client's methods the Guardian evaluates, in the
client's order), `selected_transport` and `timeout_config.default_ms`; plus
`signature_algorithms_supported: ["HMAC-SHA256"]` (T02-5), `skew_window_ms`,
`policy_requires_provenance` and `on_decision_failure: "deny"`. The last is
fixed: HERA's failure policy is deny (X-05, X-08), and an omitted field means
the fail-open `proceed`. No profile is accepted or declared here (P-T, P-C
and P-A are undecided)."""

from guardian.acs_guardian.config import GuardianConfig
from guardian.acs_guardian.sessions import Session
from guardian.shared.acs.builders import ACS_VERSION  # one constant for results and sessions
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.schemas import definition_validator
from guardian.shared.acs.signing import ALGORITHM

SUPPORTED_VERSIONS = (ACS_VERSION,)


def check_client_hello(payload) -> dict:
    if not definition_validator("handshake.json", "ClientHello").is_valid(payload):
        raise AcsError("payload.schema")
    return payload


def negotiate(params: dict, hello: dict, config: GuardianConfig,
              session_id: str) -> tuple[Session, dict]:
    """The session to establish and its ServerHello, or a refusal."""
    if params["acs_version"] != ACS_VERSION or ACS_VERSION not in hello["acs_versions_supported"]:
        raise AcsError("version.unsupported")
    if config.selected_transport not in hello["transports_supported"]:
        raise AcsError("session.transport_not_supported")
    if config.policy_requires_provenance and hello["provenance_producer"] == "none":
        raise AcsError("provenance.required")
    offered = hello.get("profiles_supported", [])
    if not config.profiles_required <= set(offered):  # conformance.md "Profile declaration"
        raise AcsError("session.profile_required")
    implemented = hello["methods_implemented"]
    evaluated = tuple(dict.fromkeys(m for m in implemented if m in config.methods_evaluated))
    server_hello = {
        "negotiated_version": ACS_VERSION,
        "methods_evaluated": list(evaluated),
        "selected_transport": config.selected_transport,
        "signature_algorithms_supported": [ALGORITHM],
        "timeout_config": {"default_ms": config.timeout_default_ms},
        "skew_window_ms": config.skew_window_ms,
        "on_decision_failure": "deny",
        "policy_requires_provenance": config.policy_requires_provenance,
    }
    accepted = list(dict.fromkeys(p for p in offered if p in config.profiles_accepted))
    if accepted:
        server_hello["profiles_accepted"] = accepted
    if config.agbom_serialisations:
        server_hello["agbom_serializations_supported"] = list(config.agbom_serialisations)
    if config.ocsf_trace:
        server_hello["trace_emission"] = {"otel_enabled": False, "ocsf_enabled": True}
    if not definition_validator("handshake.json", "ServerHello").is_valid(server_hello):
        raise AcsError("internal.server_hello_invalid")
    session = Session(session_id=session_id, negotiated_version=ACS_VERSION,
                      methods_implemented=frozenset(implemented), methods_evaluated=evaluated)
    return session, server_hello
