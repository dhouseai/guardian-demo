# component: shared_mimo_hub
# role: model_execution_provenance
# consumes: guardian/shared/model_host/identity.py, guardian/shared/model_host/weights.py,
#           guardian/shared/model_host/role_bindings.py
# produces: ExecutionProvenance, ProvenanceUnavailable, stamp_provenance, check_role,
#           ROLE_WORKER, LIVE_ROLES, ATDP_PROVENANCE_KEY
# db_role: none

"""Execution provenance (Phase 3 Q3/D-10, step S7).

What a model-backed execution records about what produced it, as served,
not as requested:
- role: the HERA role that ran it. D-09 makes worker the only live role, so
  any other role is refused (adding one needs a D-09 amendment).
- requested_key: the model key the caller or path asked for. A label, not
  identity.
- served_key: the model key the host actually served. The same as
  requested_key until a role resolver (S5) can substitute another model;
  the two stay separate so that substitution is recordable.
- served_identity: the ModelIdentity (weights_sha256) of the weights the
  serving process was verified on at load (S6). Taken from that check,
  never from the key, the path or the catalogue, and never hashed again.
- serving_configuration: the served model's ServingConfig. Not identity.
- runtime: the RuntimeIdentity of what serves it. Not identity; an unknown
  version or flavour stays None.
- weights_basis: the S6 check's basis. Q4 has one, "verified": a load that
  can't be verified is refused, so there is no provenance without it.

stamp_provenance() builds the record from the host's state, and refuses
(ProvenanceUnavailable) when the serving process has no verified check;
The model host's server half (not in this repository) calls it for the process
it checks out. The record is immutable and serialisable: as_dict() for audit or
result metadata, and atdp_metadata_json() for ATDPStepEvent.metadata_json,
the frozen ATDP schema's existing extension field. ATDPHeader.model_id
keeps its meaning (the caller's producer label) and isn't replaced by this.
from_dict() reads as_dict()'s form back, for HERA core receiving the host's
record across HTTP (S8, role_wire). No store, registry or history is kept
here (D-08).
"""

import json
from dataclasses import asdict, dataclass, fields
from typing import Optional

from guardian.shared.model_host.identity import ModelIdentity, RuntimeIdentity, ServingConfig

# D-09's live roles and their check live with the role bindings (S5).
from guardian.shared.model_host.role_bindings import (  # noqa: F401  (re-exported)
    LIVE_ROLES,
    ROLE_WORKER,
    check_role,
)
from guardian.shared.model_host.weights import WEIGHTS_VERIFIED, WeightsCheck

WEIGHTS_BASES = frozenset({WEIGHTS_VERIFIED})  # Q4: a load is verified or refused
ATDP_PROVENANCE_KEY = "execution_provenance"  # its key in ATDPStepEvent.metadata_json


class ProvenanceUnavailable(RuntimeError):
    """No provenance can be stamped for served_key without claiming more than
    the host knows: it isn't serving that model from a verified load."""

    def __init__(self, served_key: str, reason: str):
        super().__init__(f"{served_key}: no execution provenance ({reason})")
        self.served_key = served_key
        self.reason = reason


@dataclass(frozen=True)
class ExecutionProvenance:
    role: str
    requested_key: str
    served_key: str
    served_identity: ModelIdentity
    serving_configuration: ServingConfig
    runtime: RuntimeIdentity
    weights_basis: str

    def __post_init__(self):
        check_role(self.role)
        for name in ("requested_key", "served_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        for name, kind in (
            ("served_identity", ModelIdentity),
            ("serving_configuration", ServingConfig),
            ("runtime", RuntimeIdentity),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be a {kind.__name__}, got {getattr(self, name)!r}")
        if self.weights_basis not in WEIGHTS_BASES:
            raise ValueError(f"weights_basis must be {WEIGHTS_VERIFIED!r}: {self.weights_basis!r}")

    def as_dict(self) -> dict:
        """JSON-ready, each layer in its own section."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "ExecutionProvenance":
        """The record as_dict() gave, e.g. the host's across HTTP (S8),
        checked again like any other. TypeError or ValueError for anything
        else: a missing or extra field, or an invalid value."""
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError(f"not an execution provenance record: {data!r}")
        layers = {
            "served_identity": ModelIdentity,
            "serving_configuration": ServingConfig,
            "runtime": RuntimeIdentity,
        }
        return cls(**{**data, **{name: kind(**data[name]) for name, kind in layers.items()}})

    def atdp_metadata_json(self) -> str:
        """The value for ATDPStepEvent.metadata_json: this record under
        ATDP_PROVENANCE_KEY."""
        return json.dumps({ATDP_PROVENANCE_KEY: self.as_dict()}, sort_keys=True)


def stamp_provenance(
    role: str,
    requested_key: str,
    served,
    check: Optional[WeightsCheck],
    runtime: RuntimeIdentity,
) -> ExecutionProvenance:
    """The provenance of an execution served by served, the HostedModel its
    process was started with, on check (the server half's weights check for that
    process; None if it has none). ValueError for a role outside D-09 (checked
    first) or a basis other than verified; ProvenanceUnavailable when there is
    no verified load to vouch for the weights, or the check is of other
    weights than served declares."""
    check_role(role)
    key = served.model_key
    if check is None:
        raise ProvenanceUnavailable(key, "no verified load: the host isn't running it")
    if check.identity != served.identity:
        raise ProvenanceUnavailable(key, "its running process was verified on other weights")
    return ExecutionProvenance(
        role=role,
        requested_key=requested_key,
        served_key=key,
        served_identity=check.identity,
        serving_configuration=served.serving,
        runtime=runtime,
        weights_basis=check.weights_basis,
    )
