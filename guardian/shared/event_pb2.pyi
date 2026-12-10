from typing import ClassVar as _ClassVar
from typing import Optional as _Optional

from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message

DESCRIPTOR: _descriptor.FileDescriptor

class QueryIngestedEvent(_message.Message):
    __slots__ = ("query_id", "client_id", "raw_query", "timestamp", "tenant_id", "user_id")
    QUERY_ID_FIELD_NUMBER: _ClassVar[int]
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    RAW_QUERY_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    USER_ID_FIELD_NUMBER: _ClassVar[int]
    query_id: str
    client_id: str
    raw_query: str
    timestamp: str
    tenant_id: str
    user_id: str
    def __init__(
        self,
        query_id: _Optional[str] = ...,
        client_id: _Optional[str] = ...,
        raw_query: _Optional[str] = ...,
        timestamp: _Optional[str] = ...,
        tenant_id: _Optional[str] = ...,
        user_id: _Optional[str] = ...,
    ) -> None: ...

class AgentStateChangedEvent(_message.Message):
    __slots__ = ("query_id", "component_name", "previous_state", "new_state", "timestamp")
    QUERY_ID_FIELD_NUMBER: _ClassVar[int]
    COMPONENT_NAME_FIELD_NUMBER: _ClassVar[int]
    PREVIOUS_STATE_FIELD_NUMBER: _ClassVar[int]
    NEW_STATE_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    query_id: str
    component_name: str
    previous_state: str
    new_state: str
    timestamp: str
    def __init__(
        self,
        query_id: _Optional[str] = ...,
        component_name: _Optional[str] = ...,
        previous_state: _Optional[str] = ...,
        new_state: _Optional[str] = ...,
        timestamp: _Optional[str] = ...,
    ) -> None: ...
