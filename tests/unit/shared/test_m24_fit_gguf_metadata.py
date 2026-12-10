# component: m24_test_suite
# role: gguf_reader_verification
# consumes: guardian/shared/model_fit/gguf_metadata.py, tests/unit/shared/gguf_fixtures.py
# produces: pytest_m24_sub5_bug1_sub0_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SUB-0: the bounds-checked GGUF header reader. Model
files are untrusted, so most of these feed it malformed input."""

import io
import struct
from pathlib import Path

import pytest

from guardian.shared.model_fit.gguf_metadata import (
    KEPT_ARRAY_ITEMS,
    MAX_STRING_BYTES,
    ArrayInfo,
    GgufError,
    GgufTruncated,
    read_gguf,
    read_gguf_file,
)
from tests.unit.shared.gguf_fixtures import (
    ARRAY,
    I32,
    STRING,
    U32,
    U64,
    gguf_bytes,
    meta,
    tensor,
)

BASIC_META = [
    meta("general.architecture", "llama"),
    meta("llama.block_count", 2),
    meta("llama.rope.freq_base", 10000.0),
    meta("general.flag", True),
    meta("llama.attention.head_count_kv", (I32, [4, 0]), ARRAY),
]
BASIC_TENSORS = [
    tensor("token_embd.weight", (64, 10), 8),
    tensor("blk.0.attn_q.weight", (256, 4), 14),
    tensor("output_norm.weight", (64,), 0),
]


def parse(data: bytes, **kwargs):
    return read_gguf(io.BytesIO(data), **kwargs)


def header_length(entries, tensors) -> int:
    return len(gguf_bytes(entries, tensors, data=False))


def test_parses_metadata_and_tensors():
    info = parse(gguf_bytes(BASIC_META, BASIC_TENSORS))
    assert info.version == 3
    assert info.architecture == "llama"
    assert info.metadata["llama.block_count"] == 2
    assert info.metadata["llama.rope.freq_base"] == pytest.approx(10000.0)
    assert info.metadata["general.flag"] is True
    assert info.arch_value("attention.head_count_kv") == [4, 0]
    assert info.arch_value("missing", 7) == 7
    embd = info.tensor("token_embd.weight")
    assert embd.shape == (64, 10) and embd.type_name == "Q8_0"
    assert embd.n_bytes == 64 * 10 // 32 * 34
    assert info.tensor("blk.0.attn_q.weight").n_bytes == 4 * 210
    assert info.tensor("output_norm.weight").n_bytes == 256
    assert info.tensor_bytes == 680 + 840 + 256
    assert info.tensor("nope") is None


def test_data_section_starts_aligned_after_the_header():
    entries = BASIC_META + [meta("general.alignment", 64)]
    info = parse(gguf_bytes(entries, BASIC_TENSORS, alignment=64))
    assert info.alignment == 64
    assert info.header_bytes == header_length(entries, BASIC_TENSORS)
    assert info.data_offset % 64 == 0 and 0 <= info.data_offset - info.header_bytes < 64


def test_version_2_is_accepted():
    assert parse(gguf_bytes(BASIC_META, BASIC_TENSORS, version=2)).version == 2


def test_long_arrays_are_kept_only_as_their_length():
    tokens = ["t"] * (KEPT_ARRAY_ITEMS + 1)
    scores = list(range(KEPT_ARRAY_ITEMS + 5))
    entries = BASIC_META + [
        meta("tokenizer.ggml.tokens", (STRING, tokens), ARRAY),
        meta("tokenizer.ggml.token_type", (I32, scores), ARRAY),
    ]
    info = parse(gguf_bytes(entries, BASIC_TENSORS))
    assert info.metadata["tokenizer.ggml.tokens"] == ArrayInfo(STRING, KEPT_ARRAY_ITEMS + 1)
    assert info.metadata["tokenizer.ggml.token_type"] == ArrayInfo(I32, KEPT_ARRAY_ITEMS + 5)
    assert info.tensor("output_norm.weight") is not None  # parsing continued past them


def test_every_prefix_of_the_header_is_truncated():
    data = gguf_bytes(BASIC_META, BASIC_TENSORS)
    for end in range(header_length(BASIC_META, BASIC_TENSORS)):
        with pytest.raises(GgufTruncated):
            parse(data[:end])


def test_the_header_alone_is_enough():
    header = gguf_bytes(BASIC_META, BASIC_TENSORS, data=False)
    assert parse(header).tensor("blk.0.attn_q.weight") is not None


def test_header_larger_than_the_limit_is_refused_not_truncated():
    data = gguf_bytes(BASIC_META, BASIC_TENSORS)
    with pytest.raises(GgufError) as excinfo:
        parse(data, max_header_bytes=100)
    assert not isinstance(excinfo.value, GgufTruncated)


@pytest.mark.parametrize(
    "data, message",
    [
        (b"GGML" + b"\0" * 20, "magic"),
        (b"GGUF" + struct.pack("<IQQ", 1, 0, 0), "version"),
        (b"GGUF" + struct.pack("<IQQ", 3, 1 << 40, 0), "tensor count"),
        (b"GGUF" + struct.pack("<IQQ", 3, 0, 1 << 40), "metadata count"),
        (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 60), "string length"),
    ],
)
def test_malformed_preambles_raise(data, message):
    with pytest.raises(GgufError, match=message):
        parse(data)


def _one_kv(value_type: int, payload: bytes) -> bytes:
    key = b"k"
    return (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<I", value_type)
        + payload
    )


def test_a_huge_array_count_is_refused_before_reading_it():
    with pytest.raises(GgufError, match="array length"):
        parse(_one_kv(ARRAY, struct.pack("<IQ", U32, 1 << 50)))


def test_nested_arrays_are_refused():
    with pytest.raises(GgufError, match="nested"):
        parse(_one_kv(ARRAY, struct.pack("<IQ", ARRAY, 1)))


def test_unknown_value_type_is_refused():
    with pytest.raises(GgufError, match="value type"):
        parse(_one_kv(99, b""))


def test_string_just_over_the_limit_is_refused():
    with pytest.raises(GgufError, match="string length"):
        parse(_one_kv(STRING, struct.pack("<Q", MAX_STRING_BYTES + 1)))


def test_invalid_utf8_is_refused():
    with pytest.raises(GgufError, match="UTF-8"):
        parse(_one_kv(STRING, struct.pack("<Q", 2) + b"\xff\xfe"))


def test_duplicate_keys_are_refused():
    entries = BASIC_META + [meta("llama.block_count", 3)]
    with pytest.raises(GgufError, match="duplicate metadata"):
        parse(gguf_bytes(entries, BASIC_TENSORS))


@pytest.mark.parametrize("alignment", [0, 3, 48])
def test_alignment_must_be_a_power_of_two(alignment):
    entries = BASIC_META + [meta("general.alignment", alignment)]
    with pytest.raises(GgufError, match="alignment"):
        parse(gguf_bytes(entries, [], data=False))


def _tensor_header(name: bytes, dims, ggml_type: int, offset: int = 0) -> bytes:
    return (
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 0)
        + struct.pack("<Q", len(name))
        + name
        + struct.pack("<I", len(dims))
        + b"".join(struct.pack("<Q", d) for d in dims)
        + struct.pack("<IQ", ggml_type, offset)
    )


@pytest.mark.parametrize(
    "dims, ggml_type, offset, message",
    [
        ((64,), 5, 0, "unknown ggml type"),
        ((64, 1, 1, 1, 1), 0, 0, "dimensions"),
        ((), 0, 0, "dimensions"),
        ((64, 0), 0, 0, "invalid shape"),
        ((1 << 41,), 0, 0, "invalid shape"),
        ((40,), 8, 0, "multiple of 32"),
        ((64,), 0, 7, "misaligned"),
    ],
)
def test_malformed_tensors_raise(dims, ggml_type, offset, message):
    with pytest.raises(GgufError, match=message):
        parse(_tensor_header(b"t", dims, ggml_type, offset))


def test_duplicate_tensor_names_are_refused():
    tensors = [tensor("a", (32,)), tensor("a", (32,))]
    with pytest.raises(GgufError, match="duplicated"):
        parse(gguf_bytes(BASIC_META, tensors))


def test_file_reader_checks_tensors_against_the_file_size(tmp_path):
    path = tmp_path / "model.gguf"
    data = gguf_bytes(BASIC_META, BASIC_TENSORS)
    path.write_bytes(data)
    assert read_gguf_file(path).tensor_bytes == 680 + 840 + 256
    path.write_bytes(data[:-1])
    with pytest.raises(GgufError, match="past the end"):
        read_gguf_file(path)


def test_architecture_is_required():
    info = parse(gguf_bytes([meta("x.y", 1)], []))
    with pytest.raises(GgufError, match="architecture"):
        _ = info.architecture


def test_scalar_types_decode():
    entries = BASIC_META + [meta("a.u64", 1 << 40, U64), meta("a.i32", -5, I32)]
    info = parse(gguf_bytes(entries, []))
    assert info.metadata["a.u64"] == 1 << 40 and info.metadata["a.i32"] == -5


REAL_ORNITH = Path.home() / ".lmstudio/models/ornith-ai/Ornith-1.0-9B-GGUF/ornith-1.0-9b-Q6_K.gguf"


@pytest.mark.skipif(not REAL_ORNITH.exists(), reason="the Ornith Q6_K file isn't on this machine")
def test_real_ornith_header():
    info = read_gguf_file(REAL_ORNITH)
    assert info.architecture == "qwen35"
    assert info.arch_value("full_attention_interval") == 4
    assert info.tensor_bytes - info.tensor("token_embd.weight").n_bytes == 6_513_936_384
