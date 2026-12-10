# component: auth_api
# role: response_contract_schemas
# consumes: none
# produces: fastapi_response_models
# db_role: none

"""Pydantic response models for guardian/auth_api/service.py's endpoints
(HERA-020-SUB-1).

Kept in their own module rather than inline in service.py so adding them
doesn't threaten that file's Law #1.1 <300-line cap. Before these
existed, every route returned a plain dict with no `response_model=`,
so FastAPI's generated OpenAPI schema described every response body as
untyped `unknown` — consumer-app's `openapi-typescript` contract
generation (Law #1.1's "generated directly from OpenAPI 3.1... schemas,
manual `any` casts strictly forbidden") had nothing real to generate
types FROM. Each model's fields are an exact match for the dict its
corresponding route already returns — this only makes the existing
response shape explicit and FastAPI-validated, it does not change any
route's runtime behavior.
"""

from typing import Dict, List

from pydantic import BaseModel


class RegisterResponse(BaseModel):
    user_id: str
    tenant_id: str
    email: str
    role: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    expires_in: int


class RevokeResponse(BaseModel):
    status: str


class WorkspaceStateResponse(BaseModel):
    user_id: str
    tenant_id: str
    workspace_path: str
    db_path: str
    total_runs_executed: int
    storage_bytes_used: int
    last_active_unix: int
    permitted_tools: List[str]


class MemoryProfileResponse(BaseModel):
    profile: str


class MemoryRecordResponse(BaseModel):
    record_id: str
    type: str
    content: str
    source_message_ids: List[str]
    priority_score: int
    created_at_ms: int
    updated_at_ms: int
    reconciliation_state: str
    metadata_json: str


class MemoryRecordsResponse(BaseModel):
    records: List[MemoryRecordResponse]


class MemoryPurgeResponse(BaseModel):
    purged_count: int


class MemoryTopicsResponse(BaseModel):
    """slug -> markdown content, one entry per topics/{slug}.md note
    UserMemoryEngine.read_topic_tracks() finds (HERA-020: the Consumer
    Memory Pyramid Dashboard's Topic Tracks List has no other source for
    this — UserMemoryEngine could read it directly since HERA-019, but
    nothing exposed it over HTTP until now)."""

    topics: Dict[str, str]
