# component: shared_acs
# role: acs_offline_schema_validators
# consumes: specification/acs/v0.1.0
# produces: BODY, validator, definition_validator, envelope_schema_name, top_level_members,
#           metadata_members, result_members, validate_payload
# db_role: none

"""Draft 2020-12 validators over the vendored ACS v0.1.0 schemas (T01),
resolved offline: every $ref resolves inside the 43 vendored files and a
remote reference is refused, never fetched. `format` stays an annotation
(the Draft 2020-12 default); T02 checks UUIDs and timestamps itself
(identifiers.py)."""

import functools
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.exceptions import NoSuchResource

from guardian.shared.acs.errors import AcsError

VENDOR = Path(__file__).resolve().parents[3] / "specification" / "acs" / "v0.1.0"
ID_BASE = "https://acs.org/schema/v0.1.0/"
# The member that holds the body, and its signature, of each envelope kind.
BODY = {"request": "params", "response": "result"}


def _offline(uri: str):
    raise NoSuchResource(ref=uri)


def _load(path: Path):
    with path.open("rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


@functools.cache
def _registry() -> Registry:
    resources = [Resource.from_contents(_load(p)) for p in sorted(VENDOR.rglob("*.json"))]
    return Registry(retrieve=_offline).with_resources((r.id(), r) for r in resources)


@functools.cache
def _schema(name: str) -> dict:
    return _registry().contents(ID_BASE + name)


@functools.cache
def validator(name: str) -> Draft202012Validator:
    """The validator for a vendored schema, by its path, e.g. "request-envelope.json"."""
    return Draft202012Validator(_schema(name), registry=_registry())


@functools.cache
def definition_validator(name: str, definition: str) -> Draft202012Validator:
    """The validator for one $defs entry of a vendored schema, e.g.
    ("handshake.json", "ClientHello") (F16-T03, the handshake messages)."""
    reference = {"$ref": f"{ID_BASE}{name}#/$defs/{definition}"}
    return Draft202012Validator(reference, registry=_registry())


def envelope_schema_name(kind: str) -> str:
    if kind not in ("request", "response"):
        raise ValueError("kind must be 'request' or 'response'")
    return f"{kind}-envelope.json"


@functools.cache
def top_level_members(kind: str) -> frozenset:
    """The top-level members the envelope schema defines (U-9: anything else is unknown)."""
    return frozenset(_schema(envelope_schema_name(kind))["properties"])


@functools.cache
def metadata_members() -> frozenset:
    return frozenset(_schema("request-envelope.json")["$defs"]["Metadata"]["properties"])


@functools.cache
def result_members() -> frozenset:
    return frozenset(_schema("response-envelope.json")["$defs"]["AcsResult"]["properties"])


def validate_payload(schema_name: str, payload) -> None:
    """Validate a hook payload against a vendored hook schema (spec §10 check
    order, step 5). Which schema a method uses is the caller's (T09-T11)."""
    if next(iter(validator(schema_name).iter_errors(payload)), None) is not None:
        raise AcsError("payload.schema")
