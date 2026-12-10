# component: shared_mimo_hub
# role: query_stream_identity_and_capabilities
# consumes: guardian/shared/auth_manager.py, guardian/shared/workspace_provisioner.py
# produces: QueryStreamRequest, resolve_authenticated_context, resolve_stream_identity
# db_role: none

"""Who is asking POST /query/stream, and which tools they may use (split out
of query_pipeline.py, which re-exports every name here).

HERA-019 resolves a verified JWT's capabilities server-side; a request with
no bearer/query token at all keeps the original Milestone 17 anonymous
contract (client-supplied user_id/tenant_id/permitted_tools) — see
resolve_authenticated_context's docstring for why that fallback exists
rather than hard-requiring auth on every caller of the pipeline.

DEFAULT_PERMITTED_TOOLS is the pipeline's default tool scope: text_search
(the retrieval hop) and SUMMARIZE_TOOL (Phase 4 P4-1: the governed worker
hop over the retrieved evidence). auth_api grants this list to a newly
registered user. summarize is honoured for an authenticated caller only:
an anonymous caller's permitted_tools come from its own request body, so
naming summarize there never buys GPU generation (query_worker_hop).

session_id may be absent or blank for an anonymous caller only (P4-SEC
F10b): HERA issues an anonymous session's ID, so a first turn has none to
send (anonymous_session). A request carrying a token still needs one: a
missing session_id is the same 422 as before, raised before the token is
checked, as pydantic did.
"""

from typing import Any, List, Optional, Tuple

import jwt
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

SUMMARIZE_TOOL = "summarize"
DEFAULT_PERMITTED_TOOLS = ["text_search", SUMMARIZE_TOOL]


class QueryStreamRequest(BaseModel):
    query: str
    session_id: Optional[str] = None  # required with a token (resolve_stream_identity)
    tenant_id: Optional[str] = None
    user_id: str = "anonymous"
    permitted_tools: List[str] = Field(default_factory=lambda: list(DEFAULT_PERMITTED_TOOLS))


def resolve_authenticated_context(
    token: str,
    auth_manager: Optional[Any] = None,
    provisioner: Optional[Any] = None,
) -> Tuple[dict, List[str]]:
    """Verifies an RS256 JWT access token and resolves the caller's
    permitted_tools strictly from their server-side UserProfile
    capabilities — never from a client-supplied request field. That is
    the capability-spoofing fix HERA-019-SUB-1 exists for: a client can
    put anything it wants in QueryStreamRequest.permitted_tools, but
    query_api's route only trusts what THIS function returns once a
    token is present. Raises ValueError (not the underlying jwt
    exception) on an invalid/expired token, so query_api's route has one
    exception type to catch regardless of which way verification failed.

    Graceful degrade: with no auth_manager AND no provisioner configured
    at all, returns anonymous claims and this pipeline's original
    default tool scope instead of raising — the "legacy or test mode"
    case HERA-019-SUB-1 calls for, so a caller that hasn't wired up auth
    infrastructure yet doesn't have to pass a real token just to invoke
    this function directly."""
    if auth_manager is None and provisioner is None:
        return {"sub": "anonymous", "tenant_id": None, "email": None, "roles": []}, list(
            DEFAULT_PERMITTED_TOOLS
        )

    try:
        claims = auth_manager.verify_access_token(token)
    except jwt.PyJWTError as exc:
        raise ValueError("Invalid or expired authentication token") from exc

    user_id = claims.get("sub")
    profile = provisioner.get_user_profile(user_id) if user_id else None
    # HasField, not truthiness: proto3 repeated fields have no way to
    # tell "never set" from "explicitly set to []" by value alone, and
    # `if profile.capabilities.permitted_tools:` treated both the same —
    # silently granting the default tool scope to a user whose
    # capabilities were deliberately revoked to zero tools. HasField on
    # the singular `capabilities` submessage itself distinguishes "no
    # CapabilityScope was ever assigned" (fall back to default) from "a
    # CapabilityScope was assigned, and it happens to list zero tools"
    # (respect that — permitted_tools stays [], denying everything).
    if profile is not None and profile.HasField("capabilities"):
        permitted_tools = list(profile.capabilities.permitted_tools)
    else:
        permitted_tools = list(DEFAULT_PERMITTED_TOOLS)

    role = claims.get("role")
    user_claims = {
        "sub": user_id,
        "tenant_id": claims.get("tenant_id"),
        "email": claims.get("email"),
        "roles": [role] if role else [],
    }
    return user_claims, permitted_tools


def resolve_stream_identity(
    request: QueryStreamRequest,
    authorization: Optional[str],
    query_token: Optional[str],
    auth_manager: Optional[Any] = None,
    provisioner: Optional[Any] = None,
) -> Tuple[Optional[str], str, List[str], bool]:
    """query_api's /query/stream route delegates its whole
    token-vs-anonymous decision here (Law #1.1: gateway stays thin).
    Extracts a Bearer header or `?token=` query-string token if either
    is present and resolves (tenant_id, user_id, permitted_tools) via
    resolve_authenticated_context; with no token at all, falls back to
    the client-supplied QueryStreamRequest fields unchanged (Milestone
    17's original anonymous contract). Raises ValueError only for an
    invalid/expired token — the route maps that to HTTP 401 — never for
    a missing tenant_id, since callers that need a 400 Bad Request there
    have to tell the two apart.

    The returned `authenticated` flag matters beyond this function: an
    anonymous caller's tenant_id/user_id come straight from the
    unauthenticated request body, so the pipeline must never let an
    anonymous request read or write the Active Memory Pyramid under an
    arbitrary client-chosen tenant_id/user_id — that would let anyone
    plant fabricated "memory" under a real victim's identity with no
    authentication at all."""
    bearer_token = (
        authorization.removeprefix("Bearer ")
        if authorization and authorization.startswith("Bearer ")
        else None
    )
    resolved_token = bearer_token or query_token
    if resolved_token and request.session_id is None:
        missing = {"type": "missing", "loc": ("body", "session_id"), "msg": "Field required"}
        raise RequestValidationError([missing])  # FastAPI's 422, as for a token-less model

    tenant_id, user_id, permitted_tools = (
        request.tenant_id,
        request.user_id,
        request.permitted_tools,
    )
    if resolved_token:
        claims, permitted_tools = resolve_authenticated_context(
            resolved_token, auth_manager=auth_manager, provisioner=provisioner
        )
        tenant_id, user_id = claims["tenant_id"], claims["sub"]
        return tenant_id, user_id, permitted_tools, True
    return tenant_id, user_id, permitted_tools, False
