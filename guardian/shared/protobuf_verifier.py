# component: shared_mimo_hub
# role: protobuf_schema_validation_helper
# consumes: google.protobuf
# produces: validate_protobuf_message
# db_role: none

"""Centralized Protobuf Schema Validation Helper (HERA-REM-002-SUB-4,
Technical Debt item 6).

Physical Law #5 requires every trajectory event, research spec, and
extracted graph triple to pass Protobuf schema validation before
persistence. Thirteen modules (in the original project, not in this repository) each
hand-duplicated the identical one-line pattern to enforce it:
`SomeMessagePb.FromString(some_message_pb.SerializeToString())` — a
serialize/re-parse round trip whose entire point is the exception a
malformed or schema-incompatible message would raise partway through,
not the re-parsed value itself (which every call site already discards).

validate_protobuf_message() is that one line, centralized instead of
reimplemented a 14th time. It does not change what gets validated or
how — `type(message).FromString(...)` reconstructs the message's own
concrete Protobuf class from the instance itself, so this works for any
generated message type without needing it passed separately.
"""


def validate_protobuf_message(message) -> None:
    """Physical Law #5 schema-validation round trip: serializes
    `message` then immediately re-parses those bytes back into a fresh
    instance of the same message type. Raises whatever the underlying
    protobuf library raises (e.g. DecodeError) if that round trip fails
    — callers rely on this raising, not on its (discarded) return
    value, to catch a malformed/incompatible message before it is
    persisted."""
    type(message).FromString(message.SerializeToString())
