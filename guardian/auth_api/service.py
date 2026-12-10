# component: auth_api
# role: thin_authentication_gateway
# consumes: guardian/shared/auth_manager.py, guardian/shared/workspace_provisioner.py,
#           guardian/shared/query_stream_identity.py
# produces: fastapi_auth_endpoints
# db_role: read_write_gateway

"""Thin FastAPI Auth & Workspace Gateway (HERA-016-SUB-3, Law #1.1 <300
lines). All cryptographic and persistence logic lives in
guardian/shared/auth_manager.py and guardian/shared/workspace_provisioner.py — this
file only does request/response shaping and HTTP status mapping, the same
split guardian/query_api/service.py already establishes."""

import time
import uuid
from pathlib import Path
from typing import List, Optional

import jwt
import redis
from fastapi import Cookie, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr, Field, field_validator

from guardian.auth_api.schemas import (
    MemoryProfileResponse,
    MemoryPurgeResponse,
    MemoryRecordsResponse,
    MemoryTopicsResponse,
    RegisterResponse,
    RevokeResponse,
    TokenResponse,
    WorkspaceStateResponse,
)
from guardian.shared.atdp_logger import is_valid_tenant_id
from guardian.shared.auth_manager import AuthManager
from guardian.shared.constants import ID_SEGMENT_REGEX
from guardian.shared.query_stream_identity import DEFAULT_PERMITTED_TOOLS
from guardian.shared.redis_connection import get_redis_client, required_redis_factory
from guardian.shared.user_memory import UserMemoryEngine
from guardian.shared.user_workspace_pb2 import CapabilityScope, UserProfile, UserRole
from guardian.shared.workspace_provisioner import (
    EmailAlreadyRegistered,
    TenantAlreadyExists,
    WorkspaceProvisioner,
)

REFRESH_COOKIE_NAME = "refresh_token"
REFRESH_COOKIE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
ACCESS_TOKEN_TTL_SECONDS = 15 * 60

auth_manager = AuthManager(redis_client=get_redis_client(), redis_factory=required_redis_factory())
provisioner = WorkspaceProvisioner()
memory_engine = UserMemoryEngine(workspace_root=str(Path(__file__).resolve().parents[2]))

app = FastAPI(title="Auth Gateway")


@app.exception_handler(redis.exceptions.RedisError)
async def redis_unavailable(request: Request, exc: redis.exceptions.RedisError) -> JSONResponse:
    """A required Redis (GUARDIAN_REDIS_URL) is unreachable or failing — see
    AuthManager's redis_factory. Retryable, so 503, never a 500."""
    return JSONResponse(
        status_code=503,
        content={"detail": "session store unavailable"},
        headers={"Retry-After": "5"},
    )


app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=12)
    # HERA-023-SUB-0: tenant_id becomes a path segment of the tenant's
    # session directory, and /query/stream refuses anything else (pattern
    # or Windows device name such as NUL), so a tenant that couldn't stream
    # is refused here (422) instead.
    tenant_id: str

    @field_validator("tenant_id")
    @classmethod
    def _tenant_id_is_a_safe_path_segment(cls, tenant_id: str) -> str:
        if not is_valid_tenant_id(tenant_id):
            raise ValueError(
                f"tenant_id must match {ID_SEGMENT_REGEX} and not be a reserved device name"
            )
        return tenant_id


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class PurgeMemoryRequest(BaseModel):
    target_record_ids: Optional[List[str]] = None
    purge_all: bool = False


def _bearer_claims(authorization: Optional[str]) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    try:
        return auth_manager.verify_access_token(authorization.removeprefix("Bearer "))
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired access token") from exc


@app.post("/auth/register", status_code=201, response_model=RegisterResponse)
async def register(request: RegisterRequest):
    if provisioner.get_user_profile_by_email(request.email) is not None:
        raise HTTPException(status_code=400, detail="User already exists")
    existing = provisioner.find_tenant_case_variant(request.tenant_id)
    if existing is not None:
        # HERA-023-SUB-0: "Acme" and "acme" would share one directory on a
        # case-insensitive filesystem.
        raise HTTPException(
            status_code=409,
            detail=f"tenant_id differs only by case from existing tenant '{existing}'",
        )
    user_id = uuid.uuid4().hex
    now = int(time.time())
    profile = UserProfile(
        user_id=user_id,
        tenant_id=request.tenant_id,
        email=request.email,
        password_hash=auth_manager.hash_password(request.password),
        role=UserRole.USER_ROLE_CONSUMER,
        # The query pipeline's own default tool scope, the names its
        # AgenticDataProxy capability gate checks against: "text_search" must
        # match exactly, or every normally-registered user gets 403'd on their
        # first authenticated /query/stream call; "summarize" grants the
        # governed worker hop (Phase 4 P4-1), without which the turn is
        # retrieval only.
        capabilities=CapabilityScope(
            permitted_tools=list(DEFAULT_PERMITTED_TOOLS), max_tokens_per_call=4000
        ),
        created_at_unix=now,
        updated_at_unix=now,
        is_active=True,
    )
    try:
        # P4-SEC F01: a registration creates a new tenant and never joins an
        # existing one; knowing a tenant's ID authorises nothing. There is no
        # authorised path for adding a user to an existing tenant yet. The
        # 409 tells anyone whether a tenant ID exists: an accepted residual
        # risk for the isolated single-customer deployment.
        provisioner.register_user(profile)
    except TenantAlreadyExists as exc:
        raise HTTPException(
            status_code=409, detail="tenant_id is already provisioned; registration can't join it"
        ) from exc
    except EmailAlreadyRegistered as exc:  # registered concurrently since the check above
        raise HTTPException(status_code=400, detail="User already exists") from exc

    return {
        "user_id": user_id,
        "tenant_id": request.tenant_id,
        "email": request.email,
        "role": UserRole.Name(profile.role),
    }


@app.post("/auth/token", response_model=TokenResponse)
async def issue_token(request: LoginRequest, response: Response):
    profile = provisioner.get_user_profile_by_email(request.email)
    if profile is None or not auth_manager.verify_password(request.password, profile.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    # Idempotent: completes a workspace a registration left unfinished (a
    # crash after its commit, or a failed undo; tenant_registration).
    provisioner.provision_workspace(tenant_id=profile.tenant_id, user_id=profile.user_id)

    access_token = auth_manager.create_access_token(
        user_id=profile.user_id, tenant_id=profile.tenant_id, role=UserRole.Name(profile.role)
    )
    refresh_token = auth_manager.create_refresh_token(user_id=profile.user_id)
    response.set_cookie(
        REFRESH_COOKIE_NAME,
        refresh_token,
        httponly=True,
        samesite="strict",
        max_age=REFRESH_COOKIE_MAX_AGE_SECONDS,
    )
    return {
        "access_token": access_token,
        "token_type": "Bearer",
        "expires_in": ACCESS_TOKEN_TTL_SECONDS,
    }


@app.post("/auth/refresh", response_model=TokenResponse)
async def refresh(
    refresh_token: Optional[str] = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
):
    if not refresh_token:
        raise HTTPException(status_code=401, detail="Missing refresh token")

    user_id = auth_manager.resolve_refresh_token(refresh_token)
    profile = provisioner.get_user_profile(user_id) if user_id else None
    if profile is None:
        raise HTTPException(status_code=401, detail="Invalid or revoked refresh token")

    access_token = auth_manager.create_access_token(
        user_id=profile.user_id, tenant_id=profile.tenant_id, role=UserRole.Name(profile.role)
    )
    return {
        "access_token": access_token,
        "token_type": "Bearer",
        "expires_in": ACCESS_TOKEN_TTL_SECONDS,
    }


@app.post("/auth/revoke", response_model=RevokeResponse)
async def revoke(
    response: Response,
    authorization: Optional[str] = Header(default=None),
    refresh_token: Optional[str] = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
):
    claims = _bearer_claims(authorization)
    if refresh_token:
        auth_manager.revoke_refresh_token(refresh_token)
    auth_manager.blacklist_access_token(claims["jti"], ttl_seconds=claims["exp"] - int(time.time()))
    response.delete_cookie(REFRESH_COOKIE_NAME)
    return {"status": "revoked"}


@app.get("/workspaces/me", response_model=WorkspaceStateResponse)
async def workspace_me(authorization: Optional[str] = Header(default=None)):
    claims = _bearer_claims(authorization)
    state = provisioner.get_workspace_state(tenant_id=claims["tenant_id"], user_id=claims["sub"])
    # HERA-020: the only place consumer-app's CapabilityScope badge can
    # read permitted_tools from — no other response body exposes it.
    profile = provisioner.get_user_profile(claims["sub"])
    permitted_tools = list(profile.capabilities.permitted_tools) if profile else []
    return {
        "user_id": state.user_id,
        "tenant_id": state.tenant_id,
        "workspace_path": state.workspace_path,
        "db_path": state.db_path,
        "total_runs_executed": state.total_runs_executed,
        "storage_bytes_used": state.storage_bytes_used,
        "last_active_unix": state.last_active_unix,
        "permitted_tools": permitted_tools,
    }


@app.get("/memory/profile", response_model=MemoryProfileResponse)
async def memory_profile(authorization: Optional[str] = Header(default=None)):
    claims = _bearer_claims(authorization)
    profile_text = memory_engine.read_profile(tenant_id=claims["tenant_id"], user_id=claims["sub"])
    return {"profile": profile_text}


@app.get("/memory/topics", response_model=MemoryTopicsResponse)
async def memory_topics(authorization: Optional[str] = Header(default=None)):
    claims = _bearer_claims(authorization)
    topics = memory_engine.read_topic_tracks(tenant_id=claims["tenant_id"], user_id=claims["sub"])
    return {"topics": topics}


@app.get("/memory/records", response_model=MemoryRecordsResponse)
async def memory_records(
    record_type: Optional[str] = None, authorization: Optional[str] = Header(default=None)
):
    claims = _bearer_claims(authorization)
    records = memory_engine.list_records(
        tenant_id=claims["tenant_id"], user_id=claims["sub"], record_type=record_type
    )
    return {"records": records}


@app.delete("/memory/purge", response_model=MemoryPurgeResponse)
async def memory_purge(
    request: PurgeMemoryRequest, authorization: Optional[str] = Header(default=None)
):
    claims = _bearer_claims(authorization)
    result = memory_engine.purge_user_memory(
        tenant_id=claims["tenant_id"],
        user_id=claims["sub"],
        target_record_ids=request.target_record_ids,
        purge_all=request.purge_all,
    )
    return {"purged_count": result["purged_count"]}
