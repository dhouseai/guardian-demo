# component: p4_security_test_suite
# role: acs_schema_vendoring_conformance_gate
# consumes: specification/acs/v0.1.0, tests/fixtures/acs/v0.1.0/envelopes
# produces: pytest_results
# db_role: none

"""Phase 4 security workstream, F16-T01 (decomposition §E, §I.1).

The vendored ACS v0.1.0 schemas must stay byte-identical to the pinned
upstream blobs at f46d260: every file matches MANIFEST.sha256, the manifest
is the recorded raw-blob manifest, and the 43 schemas rebuild the pinned Git
tree. Every schema compiles under Draft 2020-12 and every $ref resolves
inside the vendored set, offline. The envelope fixtures (synthetic data
only) validate as recorded below. Each negative fixture is checked to be a
recorded positive base with exactly one recorded change, and must produce
exactly its recorded errors (duplicates kept, oneOf branch failures included).

Two outcomes are the pinned schemas' own, recorded here, not HERA policy:
- Both envelopes close their top level (additionalProperties false), so an
  unknown top-level member is schema-invalid, although the spec's prose says
  unknown fields MUST be ignored (C-04). Unknown members below the top level
  are accepted. How the T02 parser reconciles the two is not settled here.
- Draft 2020-12 treats "format" as an annotation by default, so a request_id
  that is not a UUID is schema-valid. Whether HERA asserts formats is T02's."""

import ast
import copy
import functools
import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urljoin

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.exceptions import NoSuchResource

REPO = Path(__file__).resolve().parents[3]
VENDOR = REPO / "specification" / "acs" / "v0.1.0"
FIXTURES = REPO / "tests" / "fixtures" / "acs" / "v0.1.0" / "envelopes"

PINNED_MANIFEST_SHA256 = "9dc9c378eabd4e7438468fb612ce2dc409c0a599cef63bfa5931f9e2c1d8ed1c"
PINNED_SCHEMA_TREE = "2773185e77ec6e74af6e9201c76bb3fd4b25d6cd"
PINNED_LICENSE_SHA256 = "d6f8de797e7715cb00b8420a8fb708b3369596e65d7aa9d052e40674bf8865c9"
UPSTREAM_PREFIX = "specification/v0.1.0/"
ID_BASE = "https://acs.org/schema/v0.1.0/"
DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_COUNT = 43
NON_SCHEMA_FILES = {"LICENSE.txt", "MANIFEST.sha256", "PROVENANCE.md"}

EXPECTED_VALID = frozenset({
    "request-minimal",
    "request-full-signed",
    "request-numeric-id",
    "request-unknown-nested-fields",
    "request-format-not-asserted",
    "response-allow-minimal",
    "response-deny-signed-chain",
    "response-modify-redaction",
    "response-ask",
    "response-defer",
    "response-error-null-id",
    "response-unknown-nested-fields",
})


def _e(keyword: str, *path, detail=(), branches=()) -> tuple:
    """An error signature: keyword, instance path, detail, and failed oneOf/anyOf branches.

    detail is the missing property for "required" and the rejected members for
    "additionalProperties"; branches is ((branch index, (child signatures...)), ...)."""
    return keyword, path, tuple(detail), tuple(branches)


# negative fixture -> (positive base, the single change, the exact errors it must produce)
# A change is ("add" | "replace" | "remove", path[, value]).
NEGATIVE = {
    "request-missing-params": (
        "request-minimal", ("remove", ("params",)), [_e("required", detail=["params"])]),
    "request-wrong-jsonrpc": (
        "request-minimal", ("replace", ("jsonrpc",), "1.0"), [_e("const", "jsonrpc")]),
    "request-method-outside-namespaces": (
        "request-minimal", ("replace", ("method",), "tools/call"), [_e("pattern", "method")]),
    "request-method-empty-suffix": (
        "request-minimal", ("replace", ("method",), "steps/"), [_e("pattern", "method")]),
    "request-id-null": (
        "request-minimal", ("replace", ("id",), None),
        [_e("oneOf", "id", branches=[(0, (_e("type", "id"),)), (1, (_e("type", "id"),))])]),
    "request-bad-acs-version": (
        "request-minimal", ("replace", ("params", "acs_version"), "0.1"),
        [_e("pattern", "params", "acs_version")]),
    "request-metadata-missing-session-id": (
        "request-minimal", ("remove", ("params", "metadata", "session_id")),
        [_e("required", "params", "metadata", detail=["session_id"])]),
    "request-nonce-too-short": (
        "request-full-signed", ("replace", ("params", "nonce"), "t01-short-nonce"),
        [_e("minLength", "params", "nonce")]),
    "request-signature-unknown-algorithm": (
        "request-full-signed", ("replace", ("params", "signature", "algorithm"), "none"),
        [_e("enum", "params", "signature", "algorithm")]),
    "request-signature-missing-key-id": (
        "request-full-signed", ("remove", ("params", "signature", "key_id")),
        [_e("required", "params", "signature", detail=["key_id"])]),
    "request-unknown-environment": (
        "request-full-signed", ("replace", ("params", "metadata", "environment"), "test"),
        [_e("enum", "params", "metadata", "environment")]),
    "request-payload-not-object": (
        "request-minimal", ("replace", ("params", "payload"), []),
        [_e("type", "params", "payload")]),
    "request-unknown-top-level-member": (
        "request-minimal", ("add", ("x_t01_unknown",), True),
        [_e("additionalProperties", detail=["x_t01_unknown"])]),
    "response-result-and-error": (
        "response-allow-minimal",
        ("add", ("error",), {"code": -32600, "message": "Invalid Request"}),
        [_e("oneOf", branches=[(0, (_e("not"),)), (1, (_e("not"),))])]),
    "response-neither-result-nor-error": (
        "response-allow-minimal", ("remove", ("result",)),
        [_e("oneOf", branches=[(0, (_e("required", detail=["result"]),)),
                               (1, (_e("required", detail=["error"]),))])]),
    "response-result-with-null-id": (
        "response-allow-minimal", ("replace", ("id",), None),
        [_e("oneOf", branches=[(0, (_e("type", "id"),)),
                               (1, (_e("not"), _e("required", detail=["error"])))])]),
    "response-type-progress": (
        "response-allow-minimal", ("replace", ("result", "type"), "progress"),
        [_e("const", "result", "type")]),
    "response-unknown-decision": (
        "response-allow-minimal", ("replace", ("result", "decision"), "block"),
        [_e("enum", "result", "decision")]),
    "response-deny-without-reasoning": (
        "response-deny-signed-chain", ("remove", ("result", "reasoning")),
        [_e("required", "result", detail=["reasoning"])]),
    "response-modify-without-modifications": (
        "response-modify-redaction", ("remove", ("result", "modifications")),
        [_e("required", "result", detail=["modifications"])]),
    "response-modify-mixed-shapes": (
        "response-modify-redaction",
        ("add", ("result", "modifications", "modified_content"), "synthetic replacement"),
        [_e("oneOf", "result", "modifications",
            branches=[(0, (_e("not", "result", "modifications"),)),
                      (1, (_e("not", "result", "modifications"),))])]),
    "response-ask-without-details": (
        "response-ask", ("remove", ("result", "ask_details")),
        [_e("required", "result", detail=["ask_details"])]),
    "response-ask-zero-timeout": (
        "response-ask", ("replace", ("result", "ask_details", "timeout_seconds"), 0),
        [_e("minimum", "result", "ask_details", "timeout_seconds")]),
    "response-defer-without-details": (
        "response-defer", ("remove", ("result", "defer_details")),
        [_e("required", "result", detail=["defer_details"])]),
    "response-chain-hash-uppercase": (
        "response-deny-signed-chain", ("replace", ("result", "chain_hash"), "0123456789ABCDEF" * 4),
        [_e("pattern", "result", "chain_hash")]),
    "response-duplicate-reason-codes": (
        "response-deny-signed-chain",
        ("replace", ("result", "reason_codes"), ["pii_detected", "pii_detected"]),
        [_e("uniqueItems", "result", "reason_codes")]),
    "response-signature-unknown-algorithm": (
        "response-deny-signed-chain", ("replace", ("result", "signature", "algorithm"), "HS256"),
        [_e("enum", "result", "signature", "algorithm")]),
    "response-error-code-not-integer": (
        "response-error-null-id", ("replace", ("error", "code"), 1.5),
        [_e("type", "error", "code")]),
    "response-unknown-top-level-member": (
        "response-allow-minimal", ("add", ("x_t01_unknown",), True),
        [_e("additionalProperties", detail=["x_t01_unknown"])]),
}


def _schema_paths(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.json"))


def _manifest_entries(root: Path) -> dict[str, str]:
    entries = {}
    for line in (root / "MANIFEST.sha256").read_bytes().decode("ascii").split("\n")[:-1]:
        digest, upstream = line.split(" *", 1)
        assert upstream.startswith(UPSTREAM_PREFIX), line
        entries[upstream.removeprefix(UPSTREAM_PREFIX)] = digest
    return entries


def _manifest_mismatches(root: Path) -> list[str]:
    """Paths that are missing, extra, or whose raw bytes differ from the manifest."""
    expected = _manifest_entries(root)
    actual = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in _schema_paths(root)}
    return sorted(p for p in expected.keys() | actual.keys() if expected.get(p) != actual.get(p))


def _git_tree_sha1(directory: Path, skip: frozenset[str] = frozenset()) -> str:
    """The Git tree id of a directory, computed the way `git write-tree` does.

    Scoped to the pinned tree's shape: regular files (mode 100644, as upstream
    records them) and non-empty directories. Anything else (an empty directory,
    which Git can't hold, or a symlink) is refused, so a tree-id mismatch always
    means different bytes or names rather than a stray entry."""
    entries = []
    for child in directory.iterdir():
        if child.name in skip:
            continue
        assert not child.is_symlink(), f"unexpected symlink {child}"
        assert child.is_file() or any(child.iterdir()), f"unexpected empty directory {child}"
        name = child.name.encode()
        if child.is_dir():
            digest, mode, key = _git_tree_sha1(child), b"40000", name + b"/"
        else:
            blob = child.read_bytes()
            digest = hashlib.sha1(b"blob %d\0" % len(blob) + blob).hexdigest()
            mode, key = b"100644", name
        entries.append((key, mode + b" " + name + b"\0" + bytes.fromhex(digest)))
    body = b"".join(entry for _, entry in sorted(entries))
    return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()


def _load(path: Path):
    return json.loads(path.read_bytes())


def _offline(uri: str):
    raise NoSuchResource(ref=uri)


@functools.cache
def _registry() -> Registry:
    """Built once: a Registry is immutable, and the vendored schemas don't change."""
    resources = [Resource.from_contents(_load(VENDOR / rel)) for rel in _schema_paths(VENDOR)]
    return Registry(retrieve=_offline).with_resources((r.id(), r) for r in resources)


def _refs(node, base: str):
    """Every (base URI, $ref) pair in a schema, following any nested $id."""
    if isinstance(node, dict):
        if isinstance(node.get("$id"), str):
            base = urljoin(base, node["$id"])
        if isinstance(node.get("$ref"), str):
            yield base, node["$ref"]
        for value in node.values():
            yield from _refs(value, base)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value, base)


# --- manifest and pinned-source identity -------------------------------------------------------


def test_manifest_is_the_pinned_raw_blob_manifest():
    raw = (VENDOR / "MANIFEST.sha256").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINNED_MANIFEST_SHA256
    assert b"\r" not in raw
    lines = raw.decode("ascii").split("\n")
    assert lines[-1] == "" and len(lines) - 1 == SCHEMA_COUNT
    assert lines[:-1] == sorted(lines[:-1], key=lambda line: line.split(" *", 1)[1].encode())


def test_directory_holds_exactly_the_manifest_schemas_and_the_provenance_files():
    schemas = set(_manifest_entries(VENDOR))
    entries = {p.relative_to(VENDOR).as_posix(): p for p in VENDOR.rglob("*")}
    files = {rel for rel, p in entries.items() if p.is_file() and not p.is_symlink()}
    dirs = {rel for rel, p in entries.items() if p.is_dir()}
    expected_dirs = {parent.as_posix() for rel in schemas for parent in Path(rel).parents} - {"."}
    assert files == schemas | NON_SCHEMA_FILES
    assert dirs == expected_dirs  # no empty or stray directories
    assert set(entries) == files | dirs  # nothing else (symlinks, devices)
    assert len(_schema_paths(VENDOR)) == SCHEMA_COUNT


def test_every_vendored_schema_matches_the_manifest():
    assert _manifest_mismatches(VENDOR) == []


def test_vendored_schemas_rebuild_the_pinned_upstream_tree():
    assert _git_tree_sha1(VENDOR, skip=frozenset(NON_SCHEMA_FILES)) == PINNED_SCHEMA_TREE


@pytest.mark.parametrize("rel", _schema_paths(VENDOR))
def test_vendored_schema_keeps_upstream_lf_line_endings(rel):
    assert b"\r" not in (VENDOR / rel).read_bytes()


def test_licence_is_the_pinned_upstream_licence():
    digest = hashlib.sha256((VENDOR / "LICENSE.txt").read_bytes()).hexdigest()
    assert digest == PINNED_LICENSE_SHA256


def test_manifest_check_detects_a_crlf_converted_copy(tmp_path):
    copy = tmp_path / "v0.1.0"
    shutil.copytree(VENDOR, copy)
    target = copy / "request-envelope.json"
    target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
    assert _manifest_mismatches(copy) == ["request-envelope.json"]
    assert _git_tree_sha1(copy, skip=frozenset(NON_SCHEMA_FILES)) != PINNED_SCHEMA_TREE


# --- Draft 2020-12 compilation and offline reference resolution -------------------------------


@pytest.mark.parametrize("rel", _schema_paths(VENDOR))
def test_schema_compiles_under_draft_2020_12(rel):
    schema = _load(VENDOR / rel)
    assert schema["$schema"] == DRAFT_2020_12
    assert schema["$id"] == ID_BASE + rel
    Draft202012Validator.check_schema(schema)


@pytest.mark.parametrize("rel", _schema_paths(VENDOR))
def test_every_ref_resolves_inside_the_vendored_set(rel):
    registry = _registry()
    for base, ref in _refs(_load(VENDOR / rel), ID_BASE + rel):
        # Unresolvable (raised by lookup) fails the test; _offline forbids any fetch.
        assert registry.resolver(base_uri=base).lookup(ref).contents is not None, (rel, ref)


# --- envelope fixtures --------------------------------------------------------------------------


REQUIRED_MESSAGE = re.compile(r"^(?P<name>.+) is a required property$")


@functools.cache
def _validator(kind: str) -> Draft202012Validator:
    return Draft202012Validator(_load(VENDOR / f"{kind}-envelope.json"), registry=_registry())


def _kind(fixture: str) -> str:
    kind = fixture.split("-", 1)[0]
    assert kind in ("request", "response"), fixture
    return kind


def _missing_property(error) -> str:
    # jsonschema raises one "required" error per missing property and names it
    # only in the message, so read it from there and confirm it is really absent.
    name = ast.literal_eval(REQUIRED_MESSAGE.match(error.message)["name"])
    assert name in error.validator_value and name not in error.instance, error.message
    return name


def _rejected_members(error) -> list[str]:
    known = error.schema.get("properties", {})
    patterns = error.schema.get("patternProperties", {})
    return [
        k for k in error.instance if k not in known and not any(re.search(p, k) for p in patterns)
    ]


def _signatures(errors) -> tuple:
    """Error signatures in a deterministic order (by repr), keeping duplicates."""
    return tuple(sorted((_signature(e) for e in errors), key=repr))


def _signature(error) -> tuple:
    detail = ()
    if error.validator == "required":
        detail = (_missing_property(error),)
    elif error.validator == "additionalProperties":
        detail = tuple(sorted(_rejected_members(error)))
    branches: dict[int, list] = {}
    for child in error.context:
        branches.setdefault(child.relative_schema_path[0], []).append(child)
    failed = tuple((index, _signatures(kids)) for index, kids in sorted(branches.items()))
    return error.validator, tuple(error.absolute_path), detail, failed


def _apply(document, change):
    """The base with one change applied; refuses a change that wouldn't alter it."""
    op, path, *value = change
    result = copy.deepcopy(document)
    parent = result
    for key in path[:-1]:
        parent = parent[key]
    last = path[-1]
    if op == "remove":
        del parent[last]
    elif op == "add":
        assert last not in parent, change
        parent[last] = value[0]
    else:
        assert op == "replace" and _canonical(parent[last]) != _canonical(value[0]), change
        parent[last] = value[0]
    return result


def _canonical(document) -> str:
    # Type-strict comparison: True != 1, 1.0 != 1 as JSON text.
    return json.dumps(document, sort_keys=True)


def _fixture(folder: str, name: str):
    return _load(FIXTURES / folder / f"{name}.json")


def _fixture_names(folder: str) -> set[str]:
    return {p.stem for p in (FIXTURES / folder).iterdir()}


def test_fixture_directories_hold_only_the_recorded_json_files():
    assert {p.name for p in FIXTURES.iterdir()} == {"valid", "invalid"}
    for folder in ("valid", "invalid"):
        for entry in (FIXTURES / folder).iterdir():
            assert entry.is_file() and entry.suffix == ".json", entry
    assert _fixture_names("valid") == EXPECTED_VALID
    assert _fixture_names("invalid") == set(NEGATIVE)


@pytest.mark.parametrize("name", sorted(EXPECTED_VALID))
def test_positive_envelope_fixture_validates(name):
    errors = list(_validator(_kind(name)).iter_errors(_fixture("valid", name)))
    assert errors == [], [e.message for e in errors]


@pytest.mark.parametrize("name", sorted(NEGATIVE))
def test_negative_fixture_is_its_base_with_exactly_one_change(name):
    base, change, _ = NEGATIVE[name]
    assert base in EXPECTED_VALID and _kind(base) == _kind(name)
    expected = _apply(_fixture("valid", base), change)
    assert _canonical(_fixture("invalid", name)) == _canonical(expected)


@pytest.mark.parametrize("name", sorted(NEGATIVE))
def test_negative_envelope_fixture_fails_for_its_recorded_reason_only(name):
    errors = _validator(_kind(name)).iter_errors(_fixture("invalid", name))
    assert _signatures(errors) == tuple(sorted(NEGATIVE[name][2], key=repr))
