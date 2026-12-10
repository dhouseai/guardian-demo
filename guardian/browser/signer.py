# component: browser
# role: browser_scripted_agent_signer
# consumes: guardian/shared/acs (builders, canonical, envelope, reply_checks, signing)
# produces: ScriptedAgent, MAX_RESPONSE_BYTES
# db_role: none

"""The scripted agent's side of the wire (D-3b): it builds and signs each
request and checks each reply, with the same wire code the real client uses
(guardian.shared.acs) and none of the client itself.

The requests carry what the real client's carry: the tenant, the user
context, the turn_id inside a turn and the last verified chain head as
`metadata.session_state.chain_hash`. Payloads, provenance labels included,
are sent exactly as given: nothing is filled in, corrected or validated
here, so the Guardian is the only judge of them. Each payload is copied
through JSON first (the same values): the envelope builder refuses one object
used in two places (`params.shared_container`), which a Python caller can
make and a sequence read from JSON can't.

A reply counts as a decision only under the real client's checks: it parses
as a response, is a result (an error reply is reported with its code, and
is no decision), is signed and verifies under this session's key, echoes the
JSON-RPC id, the request_id and the ACS version, and, for a content-bearing
step, publishes a new chain head; a ServerHello must also pass every check
the real client makes, under the same reason names. A reply that fails a
check is `refused`, with the check's name, and none of its fields are
reported: what the caller sees is only what a client could verify. After a
refusal the Guardian may have chained a step
this side never accepted, so the head is unknown for the rest of the session
(the real client never trusts it again either), and run_sequence sends
nothing more.

The checks, the ClientHello and the method and profile lists are
guardian.shared.acs.reply_checks, the one copy the real client calls too
(D-3c); this package may not import the client itself."""

import itertools
import json
import uuid
from typing import Optional

from guardian.shared.acs.builders import build_request
from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.envelope import parse_response
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.reply_checks import (
    HANDSHAKE,
    chain_problem,
    reply_problem,
    server_hello_problem,
)
from guardian.shared.acs.signing import sign_request

MAX_RESPONSE_BYTES = 1 << 20  # the real client's limit (acs_client/transport.py)

class ScriptedAgent:
    def __init__(self, keyring, *, tenant_id: str, agent_id: str, user_context: dict,
                 session_id: Optional[str] = None):
        self.key_id, self._ikm = keyring.active()
        self._keyring = keyring
        self.tenant_id, self.agent_id, self._user = tenant_id, agent_id, user_context
        self.session_id = session_id or str(uuid.uuid4())
        self.head: Optional[str] = None
        self.head_known = True
        self._ids = itertools.count(1)

    def request(self, method: str, payload: dict, turn_id: Optional[str] = None,
                request_id: Optional[str] = None) -> dict:
        """The signed request envelope."""
        metadata = {"user_context": _fresh(self._user)}
        if turn_id is not None:
            metadata["turn_id"] = turn_id
        if self.head is not None and self.head_known:
            metadata["session_state"] = {"chain_hash": self.head}
        return sign_request(build_request(
            envelope_id=next(self._ids), method=method, session_id=self.session_id,
            agent_id=self.agent_id, payload=_fresh(payload), request_id=request_id,
            tenant_id=self.tenant_id, metadata=metadata), key_id=self.key_id, ikm=self._ikm)

    @staticmethod
    def body(request: dict) -> bytes:
        return canonicalize(request)

    def check(self, request: dict, raw: bytes) -> dict:
        """One step's outcome: `decision`, `error` or `refused`."""
        try:
            parsed = parse_response(raw, max_bytes=MAX_RESPONSE_BYTES)
        except AcsError as exc:
            return self.refused(exc.reason)
        if parsed.is_error_response:
            error = parsed.validated["error"]
            return {"outcome": "error", "error_code": error["code"],
                    "error_message": error.get("message")}
        refusal = reply_problem(request, parsed, session_id=self.session_id,
                                key_id=self.key_id, resolver=self._keyring.resolve)
        if refusal is not None:
            return self.refused(refusal)
        result = parsed.validated["result"]
        chain_hash = result.get("chain_hash")
        method = request["method"]
        refusal = chain_problem(method, chain_hash, self.head) or (
            server_hello_problem(result) if method == HANDSHAKE else None)
        if refusal is not None:
            return self.refused(refusal)
        self.head = chain_hash if chain_hash is not None else self.head
        return {"outcome": "decision", "decision": result["decision"],
                "policy_references": result.get("policy_references", []),
                "reason_codes": result.get("reason_codes", []), "chain_hash": chain_hash}

    def refused(self, reason: str) -> dict:
        """A refusal: also used by run_sequence when the exchange itself fails."""
        self.head_known = False
        return {"outcome": "refused", "refusal": reason}


def _fresh(value):
    """A copy with no object shared between two places."""
    return json.loads(json.dumps(value))
