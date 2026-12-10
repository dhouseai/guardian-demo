# component: m24_test_suite
# role: synthetic_gguf_writer
# consumes: none
# produces: gguf_bytes, meta, tensor
# db_role: none

"""Writes small synthetic GGUF files for the fit check's tests (HERA-024-SUB-5-BUG-1-SUB-0).

Headers only, plus zero-filled tensor data of the right size, so a test can
build any architecture's metadata without a multi-GB model file.
"""

import struct

U32, I32, F32, BOOL, STRING, ARRAY, U64 = 4, 5, 6, 7, 8, 9, 10
_FORMATS = {U32: "<I", I32: "<i", F32: "<f", U64: "<Q"}
# ggml type id -> (elements per block, bytes per block), for the types tests use
_BLOCKS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 14: (256, 210)}


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(value_type: int, value) -> bytes:
    if value_type == STRING:
        return _string(value)
    if value_type == BOOL:
        return struct.pack("<B", 1 if value else 0)
    if value_type == ARRAY:
        item_type, items = value
        return struct.pack("<IQ", item_type, len(items)) + b"".join(
            _value(item_type, item) for item in items
        )
    return struct.pack(_FORMATS[value_type], value)


def meta(key: str, value, value_type: int = None):
    """A metadata entry; the type is inferred for str, bool, int (U32) and float."""
    if value_type is None:
        value_type = {str: STRING, bool: BOOL, int: U32, float: F32}[type(value)]
    return key, value_type, value


def tensor(name: str, shape, ggml_type: int = 0):
    return name, tuple(shape), ggml_type


def tensor_size(shape, ggml_type: int) -> int:
    block, block_bytes = _BLOCKS[ggml_type]
    elements = 1
    for dim in shape:
        elements *= dim
    return elements // block * block_bytes


def gguf_bytes(entries, tensors=(), version: int = 3, alignment: int = 32, data: bool = True):
    """A GGUF file: header, then (if data) each tensor's zero-filled data,
    aligned to alignment."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(entries)))
    for key, value_type, value in entries:
        out += _string(key) + struct.pack("<I", value_type) + _value(value_type, value)
    offset = 0
    offsets = []
    for name, shape, ggml_type in tensors:
        offsets.append(offset)
        out += _string(name) + struct.pack("<I", len(shape))
        out += b"".join(struct.pack("<Q", dim) for dim in shape)
        out += struct.pack("<IQ", ggml_type, offset)
        size = tensor_size(shape, ggml_type)
        offset += -(-size // alignment) * alignment
    if data:
        out += b"\0" * (-len(out) % alignment)
        out += b"\0" * offset
    return bytes(out)
