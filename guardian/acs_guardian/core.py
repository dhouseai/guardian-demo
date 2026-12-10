# component: acs_guardian
# role: acs_guardian_protocol_entry_point
# consumes: raw_request_bytes, guardian/shared/acs, GuardianConfig, key resolver and binding
# produces: GuardianCore, AcceptedRequest, HookHandler
# db_role: none

"""The Guardian's protocol and integrity core (F16-T03): `handle(raw)` takes
one request's bytes and returns one response's bytes, and never raises
(review finding 4). It is the transport-neutral interface of AD-2
(constraint 7): no HTTP detail enters it, and a transport adapter (not built
here) only moves bytes.

**Order of checks**, each failing closed with one error reply:
1. T02 parsing: size cap, strict JSON, value domain, top-level shape (an
   array is `envelope.batch`, -32600: no batching, C-11), U-9, the pinned
   envelope schema, identifiers and timestamp syntax.
   system/ping leaves here for ping.py (C-45): always allow, unsigned, no
   state change, never an ACS-specific code.
2. handshake/hello only: the ClientHello schema (-32602).
3. Signature and session-to-key binding (admission.py; -32004, or -32603 for
   the Guardian's own key faults).
4. Timestamp skew (-32006, `data.skew_window_ms`).
5. Method: handshake/hello negotiates (handshake.py); another system/* or
   handshake/* method is `method.not_found` (-32601); anything else is a
   hook.
6. A hook: `SessionTable.admit`, one step under one lock: an established
   session and a declared method (-32003), the negotiated `acs_version`
   (-32602), a request_id new to the session (-32005), then recorded.

**After admission** a hook goes to the `hook_handler`, the decision engine's
slot (T05, with T04's chain). T03 ships none: with no handler every admitted
hook is `internal.no_decision_engine` (-32603), never an allow. A handler
returns an unsigned response to the same id: a result for the same
request_id, which the core validates and signs; or an error with a
registered code and its fixed message and nothing else, which the core
rebuilds (review finding 2: no handler text, `data` or extra member reaches
the wire). Any other output, or an exception, is -32603, except an AcsError
the handler raises on purpose (F16-T04/T05: CHAIN_MISMATCH, a tenant
mismatch, an invalid payload), which keeps its registered code and fixed
message like every other refusal here.

**Error replies** carry the mapped code and fixed message, plus `data` for
the two codes whose §17.1 fields carry no request input, chosen by code
(review finding 8). If an error reply can't be built or encoded, the
Guardian falls back to -32603 with the same id, then to a fixed -32603 with
a null id. A bug anywhere is -32603; only the exception's type is logged."""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from guardian.acs_guardian.admission import KeyBinding, check_skew, verified_key_id
from guardian.acs_guardian.config import GuardianConfig
from guardian.acs_guardian.handshake import SUPPORTED_VERSIONS, check_client_hello, negotiate
from guardian.acs_guardian.ping import is_ping, ping_reply
from guardian.acs_guardian.replies import error_reply, signed_reply, to_wire
from guardian.acs_guardian.sessions import Session, SessionTable
from guardian.shared.acs.builders import build_response
from guardian.shared.acs.envelope import ParsedEnvelope, check_envelope
from guardian.shared.acs.errors import (
    TIMESTAMP_OUT_OF_WINDOW,
    UNSUPPORTED_VERSION,
    WIRE_MESSAGES,
    AcsError,
    wire_code,
)
from guardian.shared.acs.identifiers import uuid_key
from guardian.shared.acs.signing import KeyResolver
from guardian.shared.acs.strict_json import decode_json

logger = logging.getLogger(__name__)
HELLO_METHOD = "handshake/hello"
# The reply of last resort: canonical bytes needing no builder or encoder.
LAST_RESORT = b'{"error":{"code":-32603,"message":"Internal error"},"id":null,"jsonrpc":"2.0"}'


@dataclass(frozen=True)
class AcceptedRequest:
    """A hook that passed every T03 check. `request` is read-only (T02 spec §5)."""

    request: ParsedEnvelope
    session: Session
    key_id: str


HookHandler = Callable[[AcceptedRequest], dict]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _same_id(left, right) -> bool:
    return type(left) is type(right) and left == right


class GuardianCore:
    """`lifecycle` (F16-T04/T05, optional): `prepare(params, session_id)` runs
    before a ServerHello is signed and may refuse with AcsError;
    `established(session, key_id, params)` runs once the session exists, and
    if it fails the session is ended again (-32603). `end_session` removes a
    session (sessionEnd, idle expiry): its later hooks are -32003."""

    def __init__(self, config: GuardianConfig, *, resolver: KeyResolver, binding: KeyBinding,
                 hook_handler: HookHandler | None = None,
                 clock: Callable[[], datetime] = _now, lifecycle=None):
        self._config = config
        self._resolver = resolver
        self._binding = binding
        self._hook_handler = hook_handler
        self._clock = clock
        self._lifecycle = lifecycle
        self._sessions = SessionTable(max_requests_per_session=config.max_requests_per_session,
                                      max_sessions=config.max_sessions)

    def end_session(self, session_id: str) -> None:
        self._sessions.end(session_id)

    def handle(self, raw: bytes) -> bytes:
        reply_id = None
        try:
            value = decode_json(raw, max_bytes=self._config.max_request_bytes)
            if is_ping(value):
                return to_wire(ping_reply(value, now=self._clock()))
            parsed = check_envelope(value, "request")
            reply_id = parsed.validated["id"]
            return to_wire(self._admit(parsed))
        except AcsError as exc:
            reply_id = exc.reply_id if reply_id is None else reply_id
            return self._error_bytes(exc.reason, reply_id)
        except Exception as exc:  # a bug: fail closed, log the type only
            logger.error("ACS Guardian failure: %s", type(exc).__name__)
            return self._error_bytes("internal.unexpected", reply_id)

    def _error_bytes(self, reason: str, reply_id) -> bytes:
        try:
            return to_wire(error_reply(reason, reply_id=reply_id, data=self._data(reason)))
        except Exception as exc:
            logger.error("ACS error reply failed: %s", type(exc).__name__)
        try:
            return to_wire(error_reply("internal.error_reply_failed", reply_id=reply_id))
        except Exception as exc:
            logger.error("ACS error reply failed again: %s", type(exc).__name__)
        return LAST_RESORT

    def _data(self, reason: str) -> dict | None:
        code = wire_code(reason)
        if code == UNSUPPORTED_VERSION:
            return {"supported_versions": list(SUPPORTED_VERSIONS)}
        if code == TIMESTAMP_OUT_OF_WINDOW:
            return {"skew_window_ms": self._config.skew_window_ms}
        return None

    def _admit(self, parsed: ParsedEnvelope) -> dict:
        request = parsed.validated
        params = request["params"]
        method = request["method"]
        session_id = uuid_key(params["metadata"]["session_id"], prefix="params")
        request_id = uuid_key(params["request_id"], prefix="params")
        hello = check_client_hello(params["payload"]) if method == HELLO_METHOD else None
        key_id = verified_key_id(parsed.envelope, session_id, resolver=self._resolver,
                                 binding=self._binding)
        check_skew(params["timestamp"], now=self._clock(), window_ms=self._config.skew_window_ms)
        if method == HELLO_METHOD:
            return self._handshake(request, hello, session_id, request_id, key_id)
        if method.startswith(("system/", "handshake/")):
            raise AcsError("method.not_found")
        return self._hook(parsed, session_id, request_id, key_id)

    def _handshake(self, request: dict, hello: dict, session_id: str, request_id: str,
                   key_id: str) -> dict:
        self._sessions.ensure_new(session_id, request_id)
        session, server_hello = negotiate(request["params"], hello, self._config, session_id)
        if self._lifecycle is not None:
            self._lifecycle.prepare(request["params"], session_id)
        response = build_response(envelope_id=request["id"], request_id=request_id,
                                  decision="allow", extra={"payload": server_hello})
        signed = signed_reply(response, session_id=session_id, key_id=key_id,
                              resolver=self._resolver)
        self._sessions.establish(session, request_id)
        if self._lifecycle is not None:
            try:
                self._lifecycle.established(session, key_id, request["params"])
            except Exception as exc:
                self._sessions.end(session_id)
                logger.error("ACS session setup failed: %s", type(exc).__name__)
                raise AcsError("internal.session_setup_failed") from exc
        return signed

    def _hook(self, parsed: ParsedEnvelope, session_id: str, request_id: str,
              key_id: str) -> dict:
        request = parsed.validated
        session = self._sessions.admit(session_id, request_id, method=request["method"],
                                       acs_version=request["params"]["acs_version"])
        if self._hook_handler is None:
            raise AcsError("internal.no_decision_engine")
        try:
            response = self._hook_handler(AcceptedRequest(parsed, session, key_id))
        except AcsError:  # a deliberate refusal (F16 engine): its registered code, no text
            raise
        except Exception as exc:
            logger.error("ACS hook handler failed: %s", type(exc).__name__)
            raise AcsError("internal.hook_handler_failed") from exc
        return self._finish(response, request, session_id, request_id, key_id)

    def _finish(self, response, request: dict, session_id: str, request_id: str,
                key_id: str) -> dict:
        try:
            checked = check_envelope(response, "response")
        except AcsError as exc:
            raise AcsError("internal.hook_response_invalid") from exc
        if checked.unknown_members or not _same_id(checked.validated["id"], request["id"]):
            raise AcsError("internal.hook_response_invalid")
        if checked.is_error_response:
            return self._registered_error(checked.validated["error"], request["id"])
        result = checked.validated["result"]
        if "signature" in result or uuid_key(result["request_id"], prefix="result") != request_id:
            raise AcsError("internal.hook_response_invalid")
        return signed_reply(response, session_id=session_id, key_id=key_id,
                            resolver=self._resolver)

    @staticmethod
    def _registered_error(error: dict, reply_id) -> dict:
        """A handler's error rebuilt from its code, if the code is registered
        and the error carries exactly that code's fixed message. Unsigned (U-8)."""
        code = error.get("code")
        if set(error) != {"code", "message"} or type(code) is not int or \
                WIRE_MESSAGES.get(code) != error["message"]:
            raise AcsError("internal.hook_response_invalid")
        return {"jsonrpc": "2.0", "id": reply_id,
                "error": {"code": code, "message": WIRE_MESSAGES[code]}}
