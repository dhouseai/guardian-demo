# component: shared_acs_client
# role: acs_client_session_channel
# consumes: guardian/shared/acs (builders, signing, envelope, hooks, keyring, reply_checks),
#           guardian/shared/acs_client
# produces: GuardedSession
# db_role: none

"""One ACS session (AD-5: one per HERA turn): the handshake, then signed
steps (F16-T06, T07; C-01, C-03, C-06, C-08, C-39 to C-44; FC1 to FC11).

**Key.** The keyring's active key_id and IKM are pinned when the session is
created (T12; the brief: "pin key generation and key_id when a session
starts"); every request is signed with it, every response must verify under
it. A key revoked mid-session stops resolving, so its next response can't
verify: the step fails closed.

**Handshake** (startup posture `refuse`, C-06; AD-10 (b); the brief's
settled rules, T06-a to T06-d). The session doesn't start, and the turn is
refused before any protected step, unless the answer is a schema-valid
`allow` result to this request, signed and verified under the pinned key
(an unsigned or unverifiable ServerHello is refused, U-8), carrying a
pinned-schema ServerHello with `negotiated_version` 0.1.0,
`selected_transport` `http` (U-6), `on_decision_failure` `deny` (an omitted
one means `proceed`: refused), every fail-closed method in
`methods_evaluated` (C-08: a method missing there would be allow-by-default;
a HERA extension refuses instead) and every required profile in
`profiles_accepted`. A JSON-RPC error is the Guardian's refusal (a decision,
§4.1, FC2); silence, a refused connection or a timeout is a startup failure
(FC1). Both refuse the turn and are recorded (C-07: HERA never starts
unguarded).

**Steps.** The payload is validated against its strict pinned schema before
it leaves (C-13). The request carries the turn_id inside a turn (C-21) and
the last chain head as `metadata.session_state.chain_hash` (§8.6
cross-check). A decision counts only if the answer parses, is a result (an
error is no decision, FC6), verifies under the pinned key (FC9), echoes the
JSON-RPC id and request_id (FC8, U-2), and, for a content-bearing step,
publishes a new chain_hash (C-33). Anything else is a decision failure:
`on_decision_failure: deny` (C-43, FC3 to FC6), GuardUnavailable, recorded.

**Close-out** (`closing=True`, review finding 1): the turn's last steps
after its client went away are sent without the turn's cancel token and
under one request timeout of their own. An exchange that didn't complete
leaves the head unknown (the Guardian may have chained it), so later
requests send no `session_state` cross-check.

The reply checks themselves, the ClientHello and the method and profile
lists are guardian/shared/acs/reply_checks.py, one copy shared with the
browser mode's scripted agent (D-3c)."""

import itertools
import uuid
from typing import Optional

from guardian.shared.acs.builders import build_request
from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.envelope import parse_response
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.hooks import validate_hook_payload
from guardian.shared.acs.keyring import KeyringError
from guardian.shared.acs.reply_checks import (
    HANDSHAKE,
    chain_problem,
    client_hello,
    reply_problem,
    server_hello_problem,
)
from guardian.shared.acs.signing import sign_request
from guardian.shared.acs_client.classes import Operation
from guardian.shared.acs_client.decisions import Decision
from guardian.shared.acs_client.errors import GuardConfigError, GuardUnavailable
from guardian.shared.acs_client.transport import (
    MAX_RESPONSE_BYTES,
    TransportFailure,
    TransportTimeout,
)


class GuardedSession:
    def __init__(self, *, transport, keyring, tenant_id: str, user_context: dict, audit,
                 budget, cancel=None, agent_id: str):
        try:
            self.key_id, self._ikm = keyring.active()
        except KeyringError:
            raise GuardConfigError("keyring_unusable") from None
        self._keyring, self._transport, self._audit = keyring, transport, audit
        self._budget, self._cancel = budget, cancel
        self.tenant_id, self.agent_id, self._user = tenant_id, agent_id, user_context
        self.session_id = str(uuid.uuid4())
        self.head: Optional[str] = None
        self.head_known = True
        self.hello: Optional[dict] = None
        self._ids = itertools.count(1)

    @property
    def budget(self):
        return self._budget

    def _resolve(self, key_id: str) -> bytes:
        return self._keyring.resolve(key_id)

    def _record(self, operation: str, method: str, outcome: str, reason: str, *,
                request_id=None, chain_hash=None, op_class=None) -> None:
        self._audit.record(session_id=self.session_id, request_id=request_id,
                           operation=operation, op_class=op_class, method=method,
                           outcome=outcome, reason=reason, chain_hash=chain_hash,
                           tenant_id=self.tenant_id)

    def _send(self, method: str, payload: dict, turn_id: Optional[str], closing: bool = False):
        metadata = {"user_context": self._user}
        if turn_id is not None:
            metadata["turn_id"] = turn_id
        if self.head is not None and self.head_known:
            metadata["session_state"] = {"chain_hash": self.head}
        request = sign_request(build_request(
            envelope_id=next(self._ids), method=method, session_id=self.session_id,
            agent_id=self.agent_id, payload=payload, tenant_id=self.tenant_id,
            metadata=metadata), key_id=self.key_id, ikm=self._ikm)
        server_ms = None if self.hello is None else self.hello["timeout_config"]["default_ms"]
        timeout = self._budget.close_timeout_s(server_ms) if closing \
            else self._budget.request_timeout_s(server_ms)
        if timeout <= 0:  # the turn's Guardian budget is spent: no decision can come
            raise TransportTimeout("budget_exhausted")
        try:
            with self._budget.timed():
                raw = self._transport.exchange(canonicalize(request), timeout_s=timeout,
                                               cancel=None if closing else self._cancel)
        except BaseException:
            self.head_known = False
            raise
        return request, parse_response(raw, max_bytes=MAX_RESPONSE_BYTES)

    def _verified_result(self, request: dict, parsed) -> dict:
        """The response's result if it is a usable, verified answer to request."""
        if parsed.is_error_response:
            raise GuardUnavailable(f"guardian_error_{parsed.validated['error']['code']}")
        problem = reply_problem(request, parsed, session_id=self.session_id,
                                key_id=self.key_id, resolver=self._resolve)
        if problem is not None:
            raise GuardUnavailable(problem)
        return parsed.validated["result"]

    def handshake(self) -> dict:
        try:
            request, parsed = self._send(HANDSHAKE, client_hello(), None)
            result = self._verified_result(request, parsed)
            problem = server_hello_problem(result)
            if problem is not None:
                raise GuardUnavailable(problem)
            server_hello = result["payload"]
        except (TransportFailure, AcsError, GuardUnavailable) as exc:
            reason = exc.reason if isinstance(exc, (AcsError, GuardUnavailable)) else str(exc)
            self._record("session.handshake", "handshake/hello", "refused_start", reason)
            raise GuardUnavailable(f"startup_refused:{reason}",
                                   method="handshake/hello") from None
        self.hello = server_hello
        self._record("session.handshake", "handshake/hello", "allow", "handshake_ok",
                     request_id=request["params"]["request_id"])
        return server_hello

    def note_refusal(self, operation: Operation, reason: str, request_id: str) -> None:
        """Record that the client refused a decision it received (S-04: an
        unappliable MODIFY, an ASK, an expired DEFER), beside the verdict line."""
        self._record(operation.name, operation.method, "client_refused", reason,
                     request_id=request_id, op_class=operation.op_class)

    def ping(self, *, timeout_s: float = 1.0) -> bool:
        """system/ping (C-45 client side; FC11): True if the Guardian answered
        `allow` with `status: ok`. Unsigned (§13). A failure is a transport
        signal only (it may prompt a new handshake later): it never decides a
        step, and a success proves nothing about enforcement (§13, S-08)."""
        try:
            request = build_request(envelope_id=next(self._ids), method="system/ping",
                                    session_id=self.session_id, agent_id=self.agent_id,
                                    payload={"echo": "hera"})
            raw = self._transport.exchange(canonicalize(request), timeout_s=timeout_s,
                                           cancel=self._cancel)
            result = parse_response(raw, max_bytes=MAX_RESPONSE_BYTES).validated.get("result")
        except Exception:
            return False
        return bool(result) and result["decision"] == "allow" and \
            result.get("payload", {}).get("status") == "ok"

    def step(self, operation: Operation, payload: dict, *,
             turn_id: Optional[str] = None, closing: bool = False) -> Decision:
        method = operation.method
        try:
            validate_hook_payload(method, payload, strict=True)
        except AcsError:
            self._record(operation.name, method, "failure", "client_payload_invalid",
                         op_class=operation.op_class)
            raise GuardUnavailable("client_payload_invalid", method=method) from None
        request_id = None
        try:
            request, parsed = self._send(method, payload, turn_id, closing)
            request_id = request["params"]["request_id"]
            result = self._verified_result(request, parsed)
            chain_hash = result.get("chain_hash")
            problem = chain_problem(method, chain_hash, self.head)
            if problem is not None:
                raise GuardUnavailable(problem)
        except (TransportFailure, AcsError, GuardUnavailable) as exc:
            reason = exc.reason if isinstance(exc, (AcsError, GuardUnavailable)) else str(exc)
            self._record(operation.name, method, "failure", reason, request_id=request_id,
                         op_class=operation.op_class)
            raise GuardUnavailable(reason, method=method) from None
        self.head = chain_hash if chain_hash is not None else self.head
        decision = Decision(result["decision"], request_id, chain_hash,
                            tuple(result.get("reason_codes", ())), result.get("modifications"),
                            result.get("defer_details"))
        self._record(operation.name, method, decision.decision, ",".join(decision.reason_codes)
                     or decision.decision, request_id=request_id, chain_hash=chain_hash,
                     op_class=operation.op_class)
        return decision
