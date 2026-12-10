# component: shared_acs
# role: acs_reply_acceptance_checks
# consumes: guardian/shared/acs (builders, hooks, schemas, signing)
# produces: HANDSHAKE, PROFILES, FAIL_CLOSED_METHODS, METHODS_IMPLEMENTED, client_hello,
#           reply_problem, chain_problem, server_hello_problem
# db_role: none

"""The agent side's checks on a Guardian reply, in one copy (D-3c). The HERA
client (acs_client/channel.py) and the browser mode's scripted agent
(guardian/browser/signer.py) both call them, so the two can't drift.

Each check returns None for a usable reply, or the reason name the caller
reports: the client raises it as GuardUnavailable, the scripted agent
returns it as a refusal. channel.py's docstring says what each check is for;
the names are the ones the client has always used.

`reply_problem` takes a parsed result response. An error response is the
caller's to handle before it: the client treats it as a decision failure,
the scripted agent reports its code."""

from typing import Callable, Optional

from guardian.shared.acs.builders import ACS_VERSION
from guardian.shared.acs.hooks import CONTENT_BEARING
from guardian.shared.acs.schemas import definition_validator
from guardian.shared.acs.signing import Outcome, verify_response

HANDSHAKE = "handshake/hello"
PROFILES = ["acs-core", "acs-trace", "acs-inspect", "acs-inspect-dynamic", "acs-provenance",
            "acs-audit"]
FAIL_CLOSED_METHODS = [
    "steps/sessionStart", "steps/turnStart", "steps/userMessage", "steps/toolCallRequest",
    "steps/toolCallResult", "steps/knowledgeRetrieval", "steps/memoryContextRetrieval",
    "steps/memoryStore", "steps/agentResponse", "steps/turnEnd", "steps/sessionEnd",
    "agbom/snapshot", "agbom/changed"]
METHODS_IMPLEMENTED = [*FAIL_CLOSED_METHODS, "system/ping"]


def client_hello() -> dict:
    """The ClientHello both agents send; fresh lists each time."""
    return {"acs_versions_supported": [ACS_VERSION], "methods_implemented":
            list(METHODS_IMPLEMENTED), "transports_supported": ["http"],
            "provenance_producer": "deterministic", "profiles_supported": list(PROFILES)}


def reply_problem(request: dict, parsed, *, session_id: str, key_id: str,
                  resolver: Callable[[str], bytes]) -> Optional[str]:
    """None if the result is signed and verifies under the session's pinned key,
    and answers `request` (the JSON-RPC id, of the same type, and the
    request_id) in this ACS version."""
    verification = verify_response(parsed.envelope, session_id=session_id, resolver=resolver)
    if verification.outcome is Outcome.ABSENT:
        return "unsigned_response"
    if not verification.verified or verification.key_id != key_id:
        return "bad_signature"
    result = parsed.validated["result"]
    same_id = (type(parsed.validated["id"]) is type(request["id"])
               and parsed.validated["id"] == request["id"])
    if not same_id or result["request_id"].lower() != request["params"]["request_id"]:
        return "response_mismatch"
    if result["acs_version"] != ACS_VERSION:
        return "response_version"
    return None


def chain_problem(method: str, chain_hash: Optional[str], head: Optional[str]) -> Optional[str]:
    """A content-bearing step's reply must publish a new chain head (C-33)."""
    if method in CONTENT_BEARING and (chain_hash is None or chain_hash == head):
        return "chain_not_published"
    return None


def server_hello_problem(result: dict) -> Optional[str]:
    """None if a verified handshake result carries a ServerHello to start under."""
    hello = result.get("payload")
    if result["decision"] != "allow" or not definition_validator(
            "handshake.json", "ServerHello").is_valid(hello):
        return "server_hello_invalid"
    checks = (
        (hello["negotiated_version"] == ACS_VERSION, "version_mismatch"),
        (hello["selected_transport"] == "http", "transport_mismatch"),
        (hello.get("on_decision_failure") == "deny", "failure_posture_not_deny"),
        (set(FAIL_CLOSED_METHODS) <= set(hello["methods_evaluated"]), "methods_not_evaluated"),
        (set(PROFILES) <= set(hello.get("profiles_accepted", ())), "profiles_not_accepted"),
    )
    return next((reason for passed, reason in checks if not passed), None)
