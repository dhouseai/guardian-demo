from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class UserRole(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    USER_ROLE_UNSPECIFIED: _ClassVar[UserRole]
    USER_ROLE_CONSUMER: _ClassVar[UserRole]
    USER_ROLE_DEVELOPER: _ClassVar[UserRole]
    USER_ROLE_TENANT_ADMIN: _ClassVar[UserRole]

class MemoryRecordType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    MEMORY_RECORD_TYPE_UNSPECIFIED: _ClassVar[MemoryRecordType]
    MEMORY_RECORD_TYPE_FACT: _ClassVar[MemoryRecordType]
    MEMORY_RECORD_TYPE_EVENT: _ClassVar[MemoryRecordType]
    MEMORY_RECORD_TYPE_INSTRUCTION: _ClassVar[MemoryRecordType]
    MEMORY_RECORD_TYPE_PREFERENCE: _ClassVar[MemoryRecordType]
USER_ROLE_UNSPECIFIED: UserRole
USER_ROLE_CONSUMER: UserRole
USER_ROLE_DEVELOPER: UserRole
USER_ROLE_TENANT_ADMIN: UserRole
MEMORY_RECORD_TYPE_UNSPECIFIED: MemoryRecordType
MEMORY_RECORD_TYPE_FACT: MemoryRecordType
MEMORY_RECORD_TYPE_EVENT: MemoryRecordType
MEMORY_RECORD_TYPE_INSTRUCTION: MemoryRecordType
MEMORY_RECORD_TYPE_PREFERENCE: MemoryRecordType

class MemoryRecordProto(_message.Message):
    __slots__ = ("record_id", "type", "content", "source_message_ids", "priority_score", "created_at_ms", "updated_at_ms", "reconciliation_state", "metadata_json")
    RECORD_ID_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    CONTENT_FIELD_NUMBER: _ClassVar[int]
    SOURCE_MESSAGE_IDS_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_SCORE_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_MS_FIELD_NUMBER: _ClassVar[int]
    RECONCILIATION_STATE_FIELD_NUMBER: _ClassVar[int]
    METADATA_JSON_FIELD_NUMBER: _ClassVar[int]
    record_id: str
    type: MemoryRecordType
    content: str
    source_message_ids: _containers.RepeatedScalarFieldContainer[str]
    priority_score: int
    created_at_ms: int
    updated_at_ms: int
    reconciliation_state: str
    metadata_json: str
    def __init__(self, record_id: _Optional[str] = ..., type: _Optional[_Union[MemoryRecordType, str]] = ..., content: _Optional[str] = ..., source_message_ids: _Optional[_Iterable[str]] = ..., priority_score: _Optional[int] = ..., created_at_ms: _Optional[int] = ..., updated_at_ms: _Optional[int] = ..., reconciliation_state: _Optional[str] = ..., metadata_json: _Optional[str] = ...) -> None: ...

class CapabilityScope(_message.Message):
    __slots__ = ("permitted_tools", "max_tokens_per_call", "allow_file_system_write", "allow_external_network")
    PERMITTED_TOOLS_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_PER_CALL_FIELD_NUMBER: _ClassVar[int]
    ALLOW_FILE_SYSTEM_WRITE_FIELD_NUMBER: _ClassVar[int]
    ALLOW_EXTERNAL_NETWORK_FIELD_NUMBER: _ClassVar[int]
    permitted_tools: _containers.RepeatedScalarFieldContainer[str]
    max_tokens_per_call: int
    allow_file_system_write: bool
    allow_external_network: bool
    def __init__(self, permitted_tools: _Optional[_Iterable[str]] = ..., max_tokens_per_call: _Optional[int] = ..., allow_file_system_write: _Optional[bool] = ..., allow_external_network: _Optional[bool] = ...) -> None: ...

class WorkspaceQuota(_message.Message):
    __slots__ = ("max_storage_bytes", "max_concurrent_runs", "max_memory_records")
    MAX_STORAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAX_CONCURRENT_RUNS_FIELD_NUMBER: _ClassVar[int]
    MAX_MEMORY_RECORDS_FIELD_NUMBER: _ClassVar[int]
    max_storage_bytes: int
    max_concurrent_runs: int
    max_memory_records: int
    def __init__(self, max_storage_bytes: _Optional[int] = ..., max_concurrent_runs: _Optional[int] = ..., max_memory_records: _Optional[int] = ...) -> None: ...

class UserProfile(_message.Message):
    __slots__ = ("user_id", "tenant_id", "email", "password_hash", "role", "capabilities", "created_at_unix", "updated_at_unix", "is_active")
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    EMAIL_FIELD_NUMBER: _ClassVar[int]
    PASSWORD_HASH_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_UNIX_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_UNIX_FIELD_NUMBER: _ClassVar[int]
    IS_ACTIVE_FIELD_NUMBER: _ClassVar[int]
    user_id: str
    tenant_id: str
    email: str
    password_hash: str
    role: UserRole
    capabilities: CapabilityScope
    created_at_unix: int
    updated_at_unix: int
    is_active: bool
    def __init__(self, user_id: _Optional[str] = ..., tenant_id: _Optional[str] = ..., email: _Optional[str] = ..., password_hash: _Optional[str] = ..., role: _Optional[_Union[UserRole, str]] = ..., capabilities: _Optional[_Union[CapabilityScope, _Mapping]] = ..., created_at_unix: _Optional[int] = ..., updated_at_unix: _Optional[int] = ..., is_active: _Optional[bool] = ...) -> None: ...

class UserWorkspaceState(_message.Message):
    __slots__ = ("user_id", "tenant_id", "workspace_path", "db_path", "total_runs_executed", "storage_bytes_used", "last_active_unix", "quota")
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_PATH_FIELD_NUMBER: _ClassVar[int]
    DB_PATH_FIELD_NUMBER: _ClassVar[int]
    TOTAL_RUNS_EXECUTED_FIELD_NUMBER: _ClassVar[int]
    STORAGE_BYTES_USED_FIELD_NUMBER: _ClassVar[int]
    LAST_ACTIVE_UNIX_FIELD_NUMBER: _ClassVar[int]
    QUOTA_FIELD_NUMBER: _ClassVar[int]
    user_id: str
    tenant_id: str
    workspace_path: str
    db_path: str
    total_runs_executed: int
    storage_bytes_used: int
    last_active_unix: int
    quota: WorkspaceQuota
    def __init__(self, user_id: _Optional[str] = ..., tenant_id: _Optional[str] = ..., workspace_path: _Optional[str] = ..., db_path: _Optional[str] = ..., total_runs_executed: _Optional[int] = ..., storage_bytes_used: _Optional[int] = ..., last_active_unix: _Optional[int] = ..., quota: _Optional[_Union[WorkspaceQuota, _Mapping]] = ...) -> None: ...

class UserContext(_message.Message):
    __slots__ = ("user_id", "tenant_id", "session_id", "email", "roles")
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    EMAIL_FIELD_NUMBER: _ClassVar[int]
    ROLES_FIELD_NUMBER: _ClassVar[int]
    user_id: str
    tenant_id: str
    session_id: str
    email: str
    roles: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, user_id: _Optional[str] = ..., tenant_id: _Optional[str] = ..., session_id: _Optional[str] = ..., email: _Optional[str] = ..., roles: _Optional[_Iterable[str]] = ...) -> None: ...

class ATDPHeader(_message.Message):
    __slots__ = ("trajectory_id", "context", "model_id", "timestamp_epoch_ms", "pii_redacted", "execution_envelope_version")
    TRAJECTORY_ID_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_EPOCH_MS_FIELD_NUMBER: _ClassVar[int]
    PII_REDACTED_FIELD_NUMBER: _ClassVar[int]
    EXECUTION_ENVELOPE_VERSION_FIELD_NUMBER: _ClassVar[int]
    trajectory_id: str
    context: UserContext
    model_id: str
    timestamp_epoch_ms: int
    pii_redacted: bool
    execution_envelope_version: str
    def __init__(self, trajectory_id: _Optional[str] = ..., context: _Optional[_Union[UserContext, _Mapping]] = ..., model_id: _Optional[str] = ..., timestamp_epoch_ms: _Optional[int] = ..., pii_redacted: _Optional[bool] = ..., execution_envelope_version: _Optional[str] = ...) -> None: ...

class PIIRedactionReport(_message.Message):
    __slots__ = ("items_redacted_count", "redacted_categories", "processing_time_us")
    ITEMS_REDACTED_COUNT_FIELD_NUMBER: _ClassVar[int]
    REDACTED_CATEGORIES_FIELD_NUMBER: _ClassVar[int]
    PROCESSING_TIME_US_FIELD_NUMBER: _ClassVar[int]
    items_redacted_count: int
    redacted_categories: _containers.RepeatedScalarFieldContainer[str]
    processing_time_us: int
    def __init__(self, items_redacted_count: _Optional[int] = ..., redacted_categories: _Optional[_Iterable[str]] = ..., processing_time_us: _Optional[int] = ...) -> None: ...

class ATDPStepEvent(_message.Message):
    __slots__ = ("header", "step_number", "observation_raw", "observation_redacted", "hidden_thought", "action_name", "action_payload_json", "action_outcome_json", "scalar_reward", "metadata_json", "redaction_report")
    HEADER_FIELD_NUMBER: _ClassVar[int]
    STEP_NUMBER_FIELD_NUMBER: _ClassVar[int]
    OBSERVATION_RAW_FIELD_NUMBER: _ClassVar[int]
    OBSERVATION_REDACTED_FIELD_NUMBER: _ClassVar[int]
    HIDDEN_THOUGHT_FIELD_NUMBER: _ClassVar[int]
    ACTION_NAME_FIELD_NUMBER: _ClassVar[int]
    ACTION_PAYLOAD_JSON_FIELD_NUMBER: _ClassVar[int]
    ACTION_OUTCOME_JSON_FIELD_NUMBER: _ClassVar[int]
    SCALAR_REWARD_FIELD_NUMBER: _ClassVar[int]
    METADATA_JSON_FIELD_NUMBER: _ClassVar[int]
    REDACTION_REPORT_FIELD_NUMBER: _ClassVar[int]
    header: ATDPHeader
    step_number: int
    observation_raw: str
    observation_redacted: str
    hidden_thought: str
    action_name: str
    action_payload_json: str
    action_outcome_json: str
    scalar_reward: float
    metadata_json: str
    redaction_report: PIIRedactionReport
    def __init__(self, header: _Optional[_Union[ATDPHeader, _Mapping]] = ..., step_number: _Optional[int] = ..., observation_raw: _Optional[str] = ..., observation_redacted: _Optional[str] = ..., hidden_thought: _Optional[str] = ..., action_name: _Optional[str] = ..., action_payload_json: _Optional[str] = ..., action_outcome_json: _Optional[str] = ..., scalar_reward: _Optional[float] = ..., metadata_json: _Optional[str] = ..., redaction_report: _Optional[_Union[PIIRedactionReport, _Mapping]] = ...) -> None: ...

class ProceduralGraphNode(_message.Message):
    __slots__ = ("node_id", "node_type", "predecessor_nodes", "successor_nodes", "step_constraint")
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    NODE_TYPE_FIELD_NUMBER: _ClassVar[int]
    PREDECESSOR_NODES_FIELD_NUMBER: _ClassVar[int]
    SUCCESSOR_NODES_FIELD_NUMBER: _ClassVar[int]
    STEP_CONSTRAINT_FIELD_NUMBER: _ClassVar[int]
    node_id: str
    node_type: str
    predecessor_nodes: _containers.RepeatedScalarFieldContainer[str]
    successor_nodes: _containers.RepeatedScalarFieldContainer[str]
    step_constraint: str
    def __init__(self, node_id: _Optional[str] = ..., node_type: _Optional[str] = ..., predecessor_nodes: _Optional[_Iterable[str]] = ..., successor_nodes: _Optional[_Iterable[str]] = ..., step_constraint: _Optional[str] = ...) -> None: ...

class SubgraphGuidanceRequest(_message.Message):
    __slots__ = ("tenant_id", "user_id", "session_id", "active_node_id", "k_hops", "current_observation")
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_NODE_ID_FIELD_NUMBER: _ClassVar[int]
    K_HOPS_FIELD_NUMBER: _ClassVar[int]
    CURRENT_OBSERVATION_FIELD_NUMBER: _ClassVar[int]
    tenant_id: str
    user_id: str
    session_id: str
    active_node_id: str
    k_hops: int
    current_observation: str
    def __init__(self, tenant_id: _Optional[str] = ..., user_id: _Optional[str] = ..., session_id: _Optional[str] = ..., active_node_id: _Optional[str] = ..., k_hops: _Optional[int] = ..., current_observation: _Optional[str] = ...) -> None: ...

class MATMTrajectoryChunk(_message.Message):
    __slots__ = ("chunk_id", "session_id", "sliding_window_key", "producer_agent_id", "producer_aai_score", "prm_scalar_reward", "ltrt_rerank_score", "step_content")
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    SLIDING_WINDOW_KEY_FIELD_NUMBER: _ClassVar[int]
    PRODUCER_AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    PRODUCER_AAI_SCORE_FIELD_NUMBER: _ClassVar[int]
    PRM_SCALAR_REWARD_FIELD_NUMBER: _ClassVar[int]
    LTRT_RERANK_SCORE_FIELD_NUMBER: _ClassVar[int]
    STEP_CONTENT_FIELD_NUMBER: _ClassVar[int]
    chunk_id: str
    session_id: str
    sliding_window_key: str
    producer_agent_id: str
    producer_aai_score: float
    prm_scalar_reward: float
    ltrt_rerank_score: float
    step_content: str
    def __init__(self, chunk_id: _Optional[str] = ..., session_id: _Optional[str] = ..., sliding_window_key: _Optional[str] = ..., producer_agent_id: _Optional[str] = ..., producer_aai_score: _Optional[float] = ..., prm_scalar_reward: _Optional[float] = ..., ltrt_rerank_score: _Optional[float] = ..., step_content: _Optional[str] = ...) -> None: ...

class SubgraphGuidanceResponse(_message.Message):
    __slots__ = ("synthesized_guidance", "matm_retrieval_triggered", "retrieved_chunks", "planner_confidence")
    SYNTHESIZED_GUIDANCE_FIELD_NUMBER: _ClassVar[int]
    MATM_RETRIEVAL_TRIGGERED_FIELD_NUMBER: _ClassVar[int]
    RETRIEVED_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    PLANNER_CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    synthesized_guidance: str
    matm_retrieval_triggered: bool
    retrieved_chunks: _containers.RepeatedCompositeFieldContainer[MATMTrajectoryChunk]
    planner_confidence: float
    def __init__(self, synthesized_guidance: _Optional[str] = ..., matm_retrieval_triggered: _Optional[bool] = ..., retrieved_chunks: _Optional[_Iterable[_Union[MATMTrajectoryChunk, _Mapping]]] = ..., planner_confidence: _Optional[float] = ...) -> None: ...

class MATMRerankRequest(_message.Message):
    __slots__ = ("query_context", "candidate_chunks", "top_k")
    QUERY_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    CANDIDATE_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    query_context: str
    candidate_chunks: _containers.RepeatedCompositeFieldContainer[MATMTrajectoryChunk]
    top_k: int
    def __init__(self, query_context: _Optional[str] = ..., candidate_chunks: _Optional[_Iterable[_Union[MATMTrajectoryChunk, _Mapping]]] = ..., top_k: _Optional[int] = ...) -> None: ...

class MATMRerankResponse(_message.Message):
    __slots__ = ("ranked_chunks",)
    RANKED_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    ranked_chunks: _containers.RepeatedCompositeFieldContainer[MATMTrajectoryChunk]
    def __init__(self, ranked_chunks: _Optional[_Iterable[_Union[MATMTrajectoryChunk, _Mapping]]] = ...) -> None: ...

class GraphMutationProposal(_message.Message):
    __slots__ = ("proposal_id", "proposed_delta_json", "proposing_agent_id")
    PROPOSAL_ID_FIELD_NUMBER: _ClassVar[int]
    PROPOSED_DELTA_JSON_FIELD_NUMBER: _ClassVar[int]
    PROPOSING_AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    proposal_id: str
    proposed_delta_json: str
    proposing_agent_id: str
    def __init__(self, proposal_id: _Optional[str] = ..., proposed_delta_json: _Optional[str] = ..., proposing_agent_id: _Optional[str] = ...) -> None: ...

class MutationCheckReport(_message.Message):
    __slots__ = ("proposal_id", "is_accepted", "combined_similarity_score", "rejection_reason", "timestamp_unix")
    PROPOSAL_ID_FIELD_NUMBER: _ClassVar[int]
    IS_ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    COMBINED_SIMILARITY_SCORE_FIELD_NUMBER: _ClassVar[int]
    REJECTION_REASON_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_UNIX_FIELD_NUMBER: _ClassVar[int]
    proposal_id: str
    is_accepted: bool
    combined_similarity_score: float
    rejection_reason: str
    timestamp_unix: int
    def __init__(self, proposal_id: _Optional[str] = ..., is_accepted: _Optional[bool] = ..., combined_similarity_score: _Optional[float] = ..., rejection_reason: _Optional[str] = ..., timestamp_unix: _Optional[int] = ...) -> None: ...
