# component: shared_mimo_hub
# role: model_host_role_wire
# consumes: guardian/shared/model_host/provenance.py, guardian/shared/model_host/role_bindings.py,
#           guardian/shared/model_host/errors.py, guardian/shared/model_host/config.py,
#           guardian/shared/model_host/lineage.py
# produces: ROLE_HEADER, PROVENANCE_HEADER, ROLES_PATH, governance_error,
#           raise_governance_error, provenance_header, provenance_from_header,
#           hosted_model_as_dict, hosted_model_from_dict
# db_role: none

"""The HERA <-> model host contract for a governed role call (Phase 3 S8).

HERA core asks for a role's model on the host's existing OpenAI-compatible
routes with one extra request header, and the host answers with one extra
response header. The OpenAI bodies and the frozen ATDP schema are unchanged.

- Request: ROLE_HEADER names the role (D-09: worker); the body's "model" is
  the key HERA core asked for, the requested_key. The host's server half
  (not in this repository) resolves the role, serves the bound model and
  relays that model's answer.
- Response: PROVENANCE_HEADER carries that execution's ExecutionProvenance
  (S7), in as_dict()'s form, as compact JSON. HERA core reads it back with
  ExecutionProvenance.from_dict() and refuses a record that's missing,
  invalid or about another request; it never builds one of its own.
- Refusals: the error body {"error": {"message", "code"}} gains "type" and
  "reason" for a governance refusal, so HERA core raises the host's error
  again (RoleNotResolvable, WeightsNotVerified, ProvenanceUnavailable), not
  a generic failure. Every other status keeps its existing meaning.
- GET ROLES_PATH<role>: the role's resolution, with every HostedModel field
  (hosted_model_as_dict), so another service (the evolution API's
  served_worker) holds the host's own resolution, rebuilt as a HostedModel.
"""

import json
from dataclasses import fields
from pathlib import Path
from typing import Optional, Tuple

from guardian.shared.model_host.config import HostedModel
from guardian.shared.model_host.errors import WeightsNotVerified
from guardian.shared.model_host.lineage import SourceRef
from guardian.shared.model_host.provenance import ExecutionProvenance, ProvenanceUnavailable
from guardian.shared.model_host.role_bindings import (
    MODEL_MISSING,
    UNSUPPORTED_ROLE,
    RoleNotResolvable,
)

ROLE_HEADER = "X-HERA-Role"
PROVENANCE_HEADER = "X-HERA-Execution-Provenance"
ROLES_PATH = "/roles/"
ROLE_NOT_RESOLVABLE = "role_not_resolvable"
WEIGHTS_NOT_VERIFIED = "weights_not_verified"
PROVENANCE_UNAVAILABLE = "provenance_unavailable"
# A bad role is the caller's; a model not served here is a 404 like any other;
# a missing binding or an invalid bound model is the host's own configuration.
_ROLE_STATUS = {UNSUPPORTED_ROLE: 400, MODEL_MISSING: 404}


def governance_error(exc: BaseException, model: Optional[str]) -> Optional[Tuple[int, str, dict]]:
    """(status, message, typed fields) for the host's answer to a governance
    refusal; None for any other error. Nothing here names a path or a hash
    (Q4): a weights refusal gives only its reason."""
    if isinstance(exc, RoleNotResolvable):
        typed = {"type": ROLE_NOT_RESOLVABLE, "reason": exc.reason, "role": exc.role}
        return _ROLE_STATUS.get(exc.reason, 500), str(exc), {**typed, "detail": exc.detail}
    if isinstance(exc, ProvenanceUnavailable):
        typed = {"type": PROVENANCE_UNAVAILABLE, "reason": exc.reason}
        return 502, str(exc), {**typed, "served_key": exc.served_key}
    if isinstance(exc, WeightsNotVerified):
        typed = {"type": WEIGHTS_NOT_VERIFIED, "reason": exc.reason}
        message = f"model {model!r} failed to load: weights {exc.reason}"
        return 502, message, {**typed, "model_key": getattr(exc, "model_key", model)}
    return None


def raise_governance_error(error) -> None:
    """Raises the host's governance refusal again from its error body's
    typed fields (governance_error); returns for an error without them: an
    untyped refusal or an inference failure."""
    if not isinstance(error, dict) or not isinstance(error.get("reason"), str):
        return
    kind, reason = error.get("type"), error["reason"]
    if kind == ROLE_NOT_RESOLVABLE:
        raise RoleNotResolvable(error.get("role"), reason, str(error.get("detail", "")))
    if kind == WEIGHTS_NOT_VERIFIED:
        raise WeightsNotVerified(str(error.get("model_key")), "refused by the model host", reason)
    if kind == PROVENANCE_UNAVAILABLE:
        raise ProvenanceUnavailable(str(error.get("served_key")), reason)


def provenance_header(record: ExecutionProvenance) -> str:
    """record as PROVENANCE_HEADER's value: as_dict() in compact JSON (ASCII)."""
    return json.dumps(record.as_dict(), sort_keys=True, separators=(",", ":"))


def provenance_from_header(value, role: str, requested_key: str) -> ExecutionProvenance:
    """The host's record of the execution that answered a role call for
    requested_key. ProvenanceUnavailable when there's none, it isn't a valid
    record, or it describes another request (another role or requested_key):
    the answer is then refused, never kept without provenance."""
    if not value:
        raise ProvenanceUnavailable(requested_key, "the model host sent no provenance")
    try:
        record = ExecutionProvenance.from_dict(json.loads(value))
    except (TypeError, ValueError, RecursionError):
        raise ProvenanceUnavailable(requested_key, "its provenance record is invalid") from None
    if record.role != role or record.requested_key != requested_key:
        raise ProvenanceUnavailable(requested_key, "its provenance is another request's")
    return record


def hosted_model_as_dict(model: HostedModel) -> dict:
    """Every HostedModel field, JSON-ready: gguf_path as a string, and
    derived_from as SourceRef.as_dict() (or None)."""
    data = {f.name: getattr(model, f.name) for f in fields(HostedModel)}
    data["gguf_path"] = str(model.gguf_path)
    data["derived_from"] = None if model.derived_from is None else model.derived_from.as_dict()
    return data


def hosted_model_from_dict(data) -> HostedModel:
    """hosted_model_as_dict()'s form as a HostedModel, checked by its own
    __post_init__. ValueError or TypeError for a missing or extra field or an
    invalid value: nothing is filled in."""
    if not isinstance(data, dict) or set(data) != {f.name for f in fields(HostedModel)}:
        raise ValueError("not a hosted model's fields")
    source = data["derived_from"]
    source = None if source is None else SourceRef.from_dict(source, "derived_from")
    return HostedModel(**{**data, "gguf_path": Path(data["gguf_path"]), "derived_from": source})
