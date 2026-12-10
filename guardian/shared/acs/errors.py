# component: shared_acs
# role: acs_error_registry_and_wire_mapping
# consumes: none
# produces: AcsError, CanonicalisationError, wire_code, wire_error
# db_role: none

"""Internal reason codes and their wire mapping (T02 spec §10, decision T02-4).

Every T02 refusal raises AcsError with a dotted internal reason. Only the
JSON-RPC and pinned §17.1 codes ever reach the wire, each with a fixed
generic message: never exception text, input values or key material.

Mapping by reason prefix (OI-1, split by location):
- parse.*     -32700  bytes that HERA's strict parser refuses
- envelope.*  -32600  the top level: not an object, batch, bad jsonrpc/method/id
- params.*    -32602  anything inside a request's params
- payload.*   -32602  hook payload schema failures
- sig.*       -32004  signature missing, malformed or not verifying
- anything else (canon.*, chain.*, result.*, internal.*) -32603: either a bug
  or a reason that never becomes a Guardian wire error (a client refusing a
  response denies; it sends nothing).

The Guardian's protocol checks (F16-T03) add the other pinned §17 and §17.1
codes, by the same prefix rule:
- method.*      -32601  a reserved-namespace method the Guardian doesn't define
- session.*     -32000  SESSION_REFUSED
- version.*     -32001  UNSUPPORTED_VERSION
- provenance.*  -32002  PROVENANCE_REQUIRED
- capability.*  -32003  CAPABILITY_NOT_NEGOTIATED
- replay.*      -32005  REPLAY_DETECTED
- skew.*        -32006  TIMESTAMP_OUT_OF_WINDOW
- chain_mismatch.* -32007 CHAIN_MISMATCH (T04: a client's session_state.chain_hash
  that disagrees with the Guardian's head). Not chain.*: those are hashing
  faults on HERA's own side and stay -32603.

The mapping applies only when a Guardian rejects a received request."""

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
SESSION_REFUSED = -32000
UNSUPPORTED_VERSION = -32001
PROVENANCE_REQUIRED = -32002
CAPABILITY_NOT_NEGOTIATED = -32003
SIGNATURE_INVALID = -32004
REPLAY_DETECTED = -32005
TIMESTAMP_OUT_OF_WINDOW = -32006
CHAIN_MISMATCH = -32007

# Fixed messages: the pinned §17 meaning or §17.1 name (spec.md:404-426).
WIRE_MESSAGES = {
    PARSE_ERROR: "Parse error",
    INVALID_REQUEST: "Invalid Request",
    METHOD_NOT_FOUND: "Method not found",
    INVALID_PARAMS: "Invalid params",
    INTERNAL_ERROR: "Internal error",
    SESSION_REFUSED: "SESSION_REFUSED",
    UNSUPPORTED_VERSION: "UNSUPPORTED_VERSION",
    PROVENANCE_REQUIRED: "PROVENANCE_REQUIRED",
    CAPABILITY_NOT_NEGOTIATED: "CAPABILITY_NOT_NEGOTIATED",
    SIGNATURE_INVALID: "SIGNATURE_INVALID",
    REPLAY_DETECTED: "REPLAY_DETECTED",
    TIMESTAMP_OUT_OF_WINDOW: "TIMESTAMP_OUT_OF_WINDOW",
    CHAIN_MISMATCH: "CHAIN_MISMATCH",
}

_PREFIX_CODES = (
    ("parse.", PARSE_ERROR),
    ("envelope.", INVALID_REQUEST),
    ("method.", METHOD_NOT_FOUND),
    ("params.", INVALID_PARAMS),
    ("payload.", INVALID_PARAMS),
    ("session.", SESSION_REFUSED),
    ("version.", UNSUPPORTED_VERSION),
    ("provenance.", PROVENANCE_REQUIRED),
    ("capability.", CAPABILITY_NOT_NEGOTIATED),
    ("sig.", SIGNATURE_INVALID),
    ("replay.", REPLAY_DETECTED),
    ("skew.", TIMESTAMP_OUT_OF_WINDOW),
    ("chain_mismatch.", CHAIN_MISMATCH),
)


class AcsError(Exception):
    """A T02 refusal. `reason` is internal; the wire sees only wire_error(reason).

    `reply_id` is the request's JSON-RPC id when it could be determined, else
    None (JSON-RPC: the error response's id is then null). `path` locates a
    value-domain failure inside the decoded document, when there is one."""

    def __init__(self, reason: str, *, reply_id=None, path: tuple = ()):
        super().__init__(reason)
        self.reason = reason
        self.reply_id = reply_id
        self.path = path


class CanonicalisationError(AcsError):
    """The one HERA canonicalisation failure type (spec §4). Its reason keeps
    the origin: a HERA domain rule (canon.<rule>) or the library's own
    exception class (canon.lib_<class>)."""


def wire_code(reason: str) -> int:
    for prefix, code in _PREFIX_CODES:
        if reason.startswith(prefix):
            return code
    return INTERNAL_ERROR


def wire_error(reason: str) -> dict:
    """The JSON-RPC error object for a refusal: code and fixed message only.

    No `data` member (OI-24): §17.1 makes it optional. The Guardian (F16-T03)
    adds, by code, the two per-code fields that carry no request input:
    -32006's skew_window_ms and -32001's supported_versions."""
    code = wire_code(reason)
    return {"code": code, "message": WIRE_MESSAGES[code]}
