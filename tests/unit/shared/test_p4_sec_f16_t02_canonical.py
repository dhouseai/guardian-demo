# component: p4_security_test_suite
# role: acs_t02_canonicalisation_gate
# consumes: guardian/shared/acs/canonical.py, tests/fixtures/acs/rfc8785
# produces: pytest_results
# db_role: none

"""F16-T02: RFC 8785 canonicalisation through canonical.py (spec §4, AD-8).

The external vectors are the RFC author's testdata (cyberphone/json-
canonicalization at 32a48195, the set RFC 8785 Appendix I names), vendored
byte for byte with a manifest, plus the RFC 8785 Appendix B number table.
Vectors inside HERA's domain must come out of canonicalize() byte-exact.
The ones HERA's stricter numeric domain refuses (OI-4: |x| > 2^53 - 1, e.g.
values.json's 1E30) must be refused by canonicalize() AND come out byte-exact
from the wrapper's library call (_jcs_bytes), so the library's conformance
is still proven on them."""

import decimal
import hashlib
import json
import struct
from pathlib import Path

import pytest
import rfc8785

from guardian.shared.acs import canonical
from guardian.shared.acs.canonical import _jcs_bytes, canonicalize
from guardian.shared.acs.errors import CanonicalisationError

REPO = Path(__file__).resolve().parents[3]
VECTORS = REPO / "tests" / "fixtures" / "acs" / "rfc8785"
MANIFEST_SHA256 = "9f7f877b8beac0519976485cf5ed756b63cd117a5e22c0d26a003403c070e61b"
NAMES = ("arrays", "french", "structures", "unicode", "values", "weird")
OUT_OF_HERA_DOMAIN = {"values": "canon.float_range"}  # 1E30 (OI-4)

# RFC 8785 Appendix B: IEEE 754 bit pattern -> JSON representation.
APPENDIX_B = (
    ("0000000000000000", "0"),
    ("8000000000000000", "0"),
    ("0000000000000001", "5e-324"),
    ("8000000000000001", "-5e-324"),
    ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"),
    ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"),
    ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"),
    ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"),
    ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"),
    ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
    ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"),
    ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"),
    ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"),
    ("becbf647612f3696", "-0.0000033333333333333333"),
    ("43143ff3c1cb0959", "1424953923781206.2"),
)


def _double(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def test_vendored_vectors_match_their_manifest():
    manifest = (VECTORS / "MANIFEST.sha256").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA256
    lines = manifest.decode("ascii").splitlines()
    assert len(lines) == 19
    for line in lines:
        digest, rel = line.split(" *", 1)
        assert hashlib.sha256((VECTORS / rel).read_bytes()).hexdigest() == digest, rel
    on_disk = {p.relative_to(VECTORS).as_posix() for p in VECTORS.rglob("*") if p.is_file()}
    assert on_disk == {line.split(" *", 1)[1] for line in lines} | {"MANIFEST.sha256",
                                                                     "PROVENANCE.md"}


@pytest.mark.parametrize("name", NAMES)
def test_external_vector(name):
    value = json.loads((VECTORS / "input" / f"{name}.json").read_bytes().decode("utf-8"))
    expected = (VECTORS / "output" / f"{name}.json").read_bytes()
    hex_form = (VECTORS / "outhex" / f"{name}.txt").read_text("ascii")
    assert bytes.fromhex("".join(hex_form.split())) == expected
    assert _jcs_bytes(value) == expected
    if name in OUT_OF_HERA_DOMAIN:
        with pytest.raises(CanonicalisationError) as caught:
            canonicalize(value)
        assert caught.value.reason == OUT_OF_HERA_DOMAIN[name]
    else:
        assert canonicalize(value) == expected


@pytest.mark.parametrize("bits,expected", APPENDIX_B)
def test_appendix_b_numbers(bits, expected):
    number = _double(bits)
    assert _jcs_bytes(number) == expected.encode("ascii")
    if abs(number) <= 2**53 - 1:
        assert canonicalize(number) == expected.encode("ascii")
    else:
        with pytest.raises(CanonicalisationError) as caught:
            canonicalize(number)
        assert caught.value.reason == "canon.float_range"


@pytest.mark.parametrize("bits", ("7fffffffffffffff", "7ff0000000000000", "fff0000000000000"))
def test_appendix_b_nan_and_infinity_fail(bits):
    with pytest.raises(CanonicalisationError) as caught:
        canonicalize(_double(bits))
    assert caught.value.reason == "canon.float_non_finite"
    with pytest.raises(CanonicalisationError) as lib:
        _jcs_bytes(_double(bits))
    assert lib.value.reason == "canon.lib_float_domain_error"


class _DictSubclass(dict):
    pass


@pytest.mark.parametrize("value", [
    (1, 2), b"x", bytearray(b"x"), decimal.Decimal("1"), {1}, frozenset({1}),
    _DictSubclass(a=1), {"a": (1,)}, object(),
])
def test_refused_python_types(value):
    with pytest.raises(CanonicalisationError) as caught:
        canonicalize(value)
    assert caught.value.reason == "canon.type"


@pytest.mark.parametrize("value,reason", [
    ({1: "a"}, "canon.member_name_type"),
    ({None: "a"}, "canon.member_name_type"),
    (2**53, "canon.integer_range"),
    (-(2**53), "canon.integer_range"),
    (1e16, "canon.float_range"),
    (9007199254740992.0, "canon.float_range"),
    ("\ud800", "canon.lone_surrogate"),
    ({"\udc00": 1}, "canon.lone_surrogate"),
])
def test_domain_refusals(value, reason):
    with pytest.raises(CanonicalisationError) as caught:
        canonicalize(value)
    assert caught.value.reason == reason


@pytest.mark.parametrize("value,expected", [
    (2**53 - 1, b"9007199254740991"),
    (-(2**53 - 1), b"-9007199254740991"),
    (9007199254740991.0, b"9007199254740991"),
    (True, b"true"),
    ("\U0001f602", "\"\U0001f602\"".encode("utf-8")),
    ({"b": [1.0, 1e3, -0.0], "a": None}, b'{"a":null,"b":[1,1000,0]}'),
])
def test_accepted_edges(value, expected):
    assert canonicalize(value) == expected


def test_depth_limit_and_self_reference():
    nested = []
    for _ in range(63):
        nested = [nested]
    assert canonicalize(nested) == b"[" * 64 + b"]" * 64
    with pytest.raises(CanonicalisationError) as caught:
        canonicalize([nested])
    assert caught.value.reason == "canon.too_deep"
    loop = {}
    loop["self"] = loop
    with pytest.raises(CanonicalisationError) as caught:
        canonicalize(loop)
    assert caught.value.reason == "canon.shared_container"  # reached twice


@pytest.mark.parametrize("raised,reason", [
    (rfc8785.IntegerDomainError(2**60), "canon.lib_integer_domain_error"),
    (rfc8785.CanonicalizationError("x"), "canon.lib_canonicalization_error"),
    (UnicodeEncodeError("utf-16-be", "\ud800", 0, 1, "surrogates not allowed"),
     "canon.lib_unicode_encode_error"),
    (RecursionError(), "canon.lib_recursion_error"),
    (ValueError("x"), "canon.lib_value_error"),
])
def test_library_failure_paths_fail_closed(monkeypatch, raised, reason):
    def boom(_value):
        raise raised
    monkeypatch.setattr(canonical.rfc8785, "dumps", boom)
    with pytest.raises(CanonicalisationError) as caught:
        canonicalize({"a": 1})
    assert caught.value.reason == reason


def test_library_paths_really_raise_what_the_wrapper_maps():
    # The two library behaviours recorded in §I.14, observed directly.
    with pytest.raises(UnicodeEncodeError):
        rfc8785.dumps({"\ud800": 1})
    deep = []
    for _ in range(5000):
        deep = [deep]
    with pytest.raises(RecursionError):
        rfc8785.dumps(deep)
    with pytest.raises(CanonicalisationError) as caught:
        _jcs_bytes({"\ud800": 1})
    assert caught.value.reason == "canon.lib_unicode_encode_error"
