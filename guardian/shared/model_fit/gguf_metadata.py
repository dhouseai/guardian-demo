# component: shared_mimo_hub
# role: gguf_header_reader
# consumes: none
# produces: GgufModelInfo, GgufTensor, GgufError, GgufTruncated, read_gguf, read_gguf_file
# db_role: none

"""A bounds-checked, pure-Python GGUF header reader (HERA-024-SUB-5-BUG-1-SUB-0).

Reads the metadata key-value pairs and the tensor table of a GGUF file (v2
or v3, little-endian) without loading any tensor data, so the fit check can
estimate a model's VRAM from the first few MB of the file: from disk, or
from an HTTP byte-range fetch before a multi-GB download (SUB-7).

Model files are untrusted input. Every length and count is checked against
fixed limits and against the bytes actually available before anything is
allocated. Input that ends early raises GgufTruncated, so a caller holding
a prefix of the file can fetch more and retry; anything malformed raises
GgufError. Large arrays (the tokenizer's vocabulary) are skipped and kept
only as their type and length.
"""

import struct
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, Optional, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = frozenset({2, 3})
DEFAULT_ALIGNMENT = 32
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_STRING_BYTES = 4 * 1024 * 1024
MAX_ARRAY_ITEMS = 16 * 1024 * 1024
MAX_KV_COUNT = 1 << 16
MAX_TENSOR_COUNT = 1 << 20
MAX_DIMS = 4
KEPT_ARRAY_ITEMS = 4096  # longer arrays are kept as an ArrayInfo only

# ggml type id -> (name, elements per block, bytes per block), from ggml.h.
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

# GGUF metadata value types -> struct format (scalars only).
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_BOOL, _STRING, _ARRAY = 7, 8, 9


class GgufError(ValueError):
    """The input isn't a GGUF file this reader supports, or is malformed."""


class GgufTruncated(GgufError):
    """The input ended before the header did; more bytes are needed."""


@dataclass(frozen=True)
class ArrayInfo:
    """An array too long to keep (e.g. tokenizer.ggml.tokens)."""

    item_type: int
    length: int


@dataclass(frozen=True)
class GgufTensor:
    name: str
    shape: Tuple[int, ...]
    ggml_type: int
    offset: int  # relative to the start of the data section
    n_bytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES[self.ggml_type][0]


@dataclass(frozen=True)
class GgufModelInfo:
    version: int
    metadata: Dict[str, Any]
    tensors: Tuple[GgufTensor, ...]
    alignment: int
    data_offset: int  # absolute offset of the (aligned) tensor data section
    header_bytes: int  # bytes consumed by the header, before alignment padding

    @property
    def architecture(self) -> str:
        arch = self.metadata.get("general.architecture")
        if not isinstance(arch, str) or not arch:
            raise GgufError("general.architecture is missing")
        return arch

    def arch_value(self, suffix: str, default: Any = None) -> Any:
        """metadata[f"{architecture}.{suffix}"], or default."""
        return self.metadata.get(f"{self.architecture}.{suffix}", default)

    @property
    def tensor_bytes(self) -> int:
        return sum(t.n_bytes for t in self.tensors)

    def tensor(self, name: str) -> Optional[GgufTensor]:
        return next((t for t in self.tensors if t.name == name), None)


class _Reader:
    def __init__(self, stream: BinaryIO, max_bytes: int):
        self._stream = stream
        self._max_bytes = max_bytes
        self.position = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.position + n > self._max_bytes:
            raise GgufError(f"the header is larger than {self._max_bytes} bytes")
        data = self._stream.read(n)
        if len(data) != n:
            raise GgufTruncated(f"input ended at byte {self.position + len(data)}")
        self.position += n
        return data

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def count(self, limit: int, what: str) -> int:
        value = self.unpack("<Q")
        if value > limit:
            raise GgufError(f"{what} {value} exceeds the limit of {limit}")
        return value

    def string(self) -> str:
        raw = self.take(self.count(MAX_STRING_BYTES, "string length"))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GgufError("a string isn't valid UTF-8") from exc

    def value(self, value_type: int) -> Any:
        if value_type in _SCALARS:
            return self.unpack(_SCALARS[value_type])
        if value_type == _BOOL:
            return self.unpack("<B") != 0
        if value_type == _STRING:
            return self.string()
        if value_type == _ARRAY:
            item_type = self.unpack("<I")
            if item_type == _ARRAY:
                raise GgufError("nested arrays aren't supported")
            length = self.count(MAX_ARRAY_ITEMS, "array length")
            if length <= KEPT_ARRAY_ITEMS:
                return [self.value(item_type) for _ in range(length)]
            if item_type in _SCALARS:
                self.take(length * struct.calcsize(_SCALARS[item_type]))
            else:
                for _ in range(length):
                    self.value(item_type)
            return ArrayInfo(item_type, length)
        raise GgufError(f"unknown metadata value type {value_type}")


def _tensor_bytes(name: str, shape: Tuple[int, ...], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPES:
        raise GgufError(f"tensor {name!r} has an unknown ggml type {ggml_type}")
    _, block, block_bytes = GGML_TYPES[ggml_type]
    if shape[0] % block:
        raise GgufError(f"tensor {name!r}: row of {shape[0]} isn't a multiple of {block}")
    elements = 1
    for dim in shape:
        elements *= dim
    return elements // block * block_bytes


def read_gguf(
    stream: BinaryIO, max_header_bytes: int = MAX_HEADER_BYTES, file_size: Optional[int] = None
) -> GgufModelInfo:
    """Parses the header from a binary stream positioned at the file's start.
    With file_size, every tensor must also lie inside the file."""
    reader = _Reader(stream, max_header_bytes)
    if reader.take(4) != GGUF_MAGIC:
        raise GgufError("not a GGUF file (bad magic number)")
    version = reader.unpack("<I")
    if version not in SUPPORTED_VERSIONS:
        raise GgufError(f"unsupported GGUF version {version}")
    n_tensors = reader.count(MAX_TENSOR_COUNT, "tensor count")
    n_kv = reader.count(MAX_KV_COUNT, "metadata count")

    metadata: Dict[str, Any] = {}
    for _ in range(n_kv):
        key = reader.string()
        if key in metadata:
            raise GgufError(f"duplicate metadata key {key!r}")
        metadata[key] = reader.value(reader.unpack("<I"))

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise GgufError(f"general.alignment must be a power of two, got {alignment!r}")

    tensors = []
    names = set()
    for _ in range(n_tensors):
        name = reader.string()
        n_dims = reader.unpack("<I")
        if not 1 <= n_dims <= MAX_DIMS:
            raise GgufError(f"tensor {name!r} has {n_dims} dimensions")
        shape = tuple(reader.unpack("<Q") for _ in range(n_dims))
        if any(dim == 0 or dim >= 1 << 40 for dim in shape):
            raise GgufError(f"tensor {name!r} has an invalid shape {shape}")
        ggml_type = reader.unpack("<I")
        offset = reader.unpack("<Q")
        if offset % alignment or name in names:
            raise GgufError(f"tensor {name!r} is misaligned or duplicated")
        names.add(name)
        tensors.append(
            GgufTensor(name, shape, ggml_type, offset, _tensor_bytes(name, shape, ggml_type))
        )

    header_bytes = reader.position
    data_offset = -(-header_bytes // alignment) * alignment
    if file_size is not None:
        for tensor in tensors:
            if data_offset + tensor.offset + tensor.n_bytes > file_size:
                raise GgufError(f"tensor {tensor.name!r} extends past the end of the file")
    return GgufModelInfo(version, metadata, tuple(tensors), alignment, data_offset, header_bytes)


def read_gguf_file(path, max_header_bytes: int = MAX_HEADER_BYTES) -> GgufModelInfo:
    """read_gguf on a local file, checking tensors against its size."""
    with open(path, "rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(0)
        return read_gguf(stream, max_header_bytes, file_size=size)
