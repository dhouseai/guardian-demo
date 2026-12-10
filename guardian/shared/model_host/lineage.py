# component: shared_mimo_hub
# role: training_base_vs_served_base_contract
# consumes: none
# produces: SourceRef, DerivedArtefact, Compatibility, compatibility, declared_source,
#           check_declarations, optional_source_ref, SOURCE_BASIS, COMPATIBLE,
#           ARCHITECTURE_MISMATCH, MISSING_SOURCE_DECLARATION, MISSING_TRAINING_SOURCE,
#           SOURCE_REF_MISMATCH
# db_role: none

"""Training base vs served base (Phase 3 D-11, step S4): semantics only.

- SourceRef(provider, artifact, revision) is an immutable source reference:
  which artefact, at which full commit, from which provider. Provider-neutral
  (Hugging Face maps to {"hf", <repo_id>, <40-hex commit>}). revision must be
  a full commit identifier, 40 or 64 hex digits: a branch, a tag or an
  abbreviated commit isn't immutable and is refused.
- A served model may declare derived_from: SourceRef (HostedModel.derived_from,
  from its host-config entry). It is beside the model's identity, never in
  it: identity stays ModelIdentity(weights_sha256) (identity.py), and no
  SourceRef is ever inferred from a key, path, publisher or hash. None is
  valid and ordinary serving never needs one. It is about the weights, so
  two entries for the same weights must declare the same (or both none).
- A DerivedArtefact (an adapter or FFT output) carries the training_source_ref
  its trainer declares, and the training base's architecture if known.

compatibility() is the one D-11 rule, for S9 to enforce:
- a known architecture mismatch (both architectures given, in GGUF
  general.architecture names, compared in lowercase, and different) is incompatible, whatever is
  declared; an equal architecture proves nothing about lineage;
- no derived_from on the served model, or no training_source_ref on the
  artefact, is incompatible: nothing is inferred;
- otherwise compatible iff the two SourceRefs are equal.

That is declared compatibility (basis "declared"): two operators' claims
that agree, not proof of how either file was produced. No lineage is
verified cryptographically, and acquisition distribution provenance isn't
lineage evidence. Training, adapter serving, promotion and release history
are Phase 6 or excluded (D-08); nothing here runs or stores anything.
"""

import re
from dataclasses import asdict, dataclass, fields
from difflib import get_close_matches
from typing import Optional

SOURCE_BASIS = "declared"  # D-11: lineage is declared, never verified in Phase 3
COMPATIBLE = "compatible"
ARCHITECTURE_MISMATCH = "architecture_mismatch"
MISSING_SOURCE_DECLARATION = "missing_source_declaration"  # served: no derived_from
MISSING_TRAINING_SOURCE = "missing_training_source"  # artefact: no training_source_ref
SOURCE_REF_MISMATCH = "source_ref_mismatch"
REASONS = frozenset(
    {
        COMPATIBLE,
        ARCHITECTURE_MISMATCH,
        MISSING_SOURCE_DECLARATION,
        MISSING_TRAINING_SOURCE,
        SOURCE_REF_MISMATCH,
    }
)

_FULL_REVISION = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
DECLARATION_KEY = "derived_from"  # the host-config entry's key


def _text(value, what: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{what} must be a non-empty string without outer spaces, got {value!r}")
    return value


@dataclass(frozen=True)
class SourceRef:
    """An immutable source reference. Equal iff all three parts are equal.
    Not model identity: it names a source, not the served weights."""

    provider: str
    artifact: str
    revision: str

    def __post_init__(self):
        _text(self.provider, "provider")
        _text(self.artifact, "artifact")
        revision = self.revision.lower() if isinstance(self.revision, str) else self.revision
        if not isinstance(revision, str) or not _FULL_REVISION.fullmatch(revision):
            raise ValueError(
                "revision must be a full commit identifier (40 or 64 hex digits), "
                f"got {self.revision!r}"
            )
        object.__setattr__(self, "revision", revision)  # hex case carries no meaning

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data, what: str = "source_ref") -> "SourceRef":
        """ValueError unless data is a mapping of exactly provider, artifact
        and revision: nothing else (a hash, a key, a path) rides in it."""
        names = {f.name for f in fields(cls)}
        if not isinstance(data, dict) or set(data) != names:
            raise ValueError(f"{what} must be an object of exactly {sorted(names)}, got {data!r}")
        try:
            return cls(**data)
        except ValueError as exc:
            raise ValueError(f"{what}: {exc}") from None


def optional_source_ref(value, what: str) -> Optional[SourceRef]:
    """value, if it is a SourceRef or None; TypeError naming what otherwise."""
    if value is not None and not isinstance(value, SourceRef):
        raise TypeError(f"{what} must be a SourceRef or None, got {value!r}")
    return value


def _squashed(name) -> str:
    return re.sub(r"[^a-z]", "", name.lower()) if isinstance(name, str) else ""


def declared_source(entry: dict, key: str) -> Optional[SourceRef]:
    """A host-config entry's derived_from declaration, or None without one
    (absent or null). A key spelled close to it (derivedFrom, derived-from,
    derived_form) is refused, not ignored: a lost declaration would refuse
    every adapter as undeclared."""
    target = _squashed(DECLARATION_KEY)
    for name in entry:
        if name != DECLARATION_KEY and get_close_matches(_squashed(name), [target]):
            raise ValueError(f"{key}: unknown key {name!r}; did you mean {DECLARATION_KEY!r}?")
    raw = entry.get(DECLARATION_KEY)
    return None if raw is None else SourceRef.from_dict(raw, f"{key}: {DECLARATION_KEY}")


def check_declarations(models) -> None:
    """ValueError if two hosted models with the same weights declare
    different derived_from (one declaring and one not included): a
    declaration is about the weights, so a verdict can't depend on which
    key serves them."""
    first = {}
    for model in models:
        other = first.setdefault(model.weights_sha256, model)
        if other.derived_from != model.derived_from:
            raise ValueError(
                f"{other.model_key} and {model.model_key} serve the same weights "
                f"but declare different {DECLARATION_KEY}"
            )


def _architecture(value, what: str) -> Optional[str]:
    """None, or the name in lowercase, as GGUF architecture names are."""
    return None if value is None else _text(value, what).lower()


@dataclass(frozen=True)
class DerivedArtefact:
    """An adapter or FFT output, as D-11 needs it. training_source_ref is the
    training base its trainer declares (None when it declares none, as no
    trainer does today); architecture is that base's GGUF-vocabulary
    architecture, None when unknown. Neither is the artefact's identity."""

    training_source_ref: Optional[SourceRef]
    architecture: Optional[str] = None

    def __post_init__(self):
        optional_source_ref(self.training_source_ref, "training_source_ref")
        object.__setattr__(self, "architecture", _architecture(self.architecture, "architecture"))


@dataclass(frozen=True)
class Compatibility:
    """The D-11 result for one artefact and one served model."""

    reason: str

    def __post_init__(self):
        if self.reason not in REASONS:
            raise ValueError(f"invalid compatibility reason {self.reason!r}")

    @property
    def compatible(self) -> bool:
        return self.reason == COMPATIBLE

    @property
    def basis(self) -> str:
        """Always declared: Phase 3 verifies no lineage."""
        return SOURCE_BASIS

    def as_dict(self) -> dict:
        return {"compatible": self.compatible, "reason": self.reason, "basis": self.basis}


def compatibility(
    artefact: DerivedArtefact, served, served_architecture: Optional[str] = None
) -> Compatibility:
    """Whether artefact may be applied to served (a HostedModel, or anything
    with its derived_from) under D-11. served_architecture is the served
    GGUF's general.architecture, None when unknown. Deterministic: the same
    inputs always give the same result. Checks nothing on disk."""
    if not isinstance(artefact, DerivedArtefact):
        raise TypeError(f"artefact must be a DerivedArtefact, got {artefact!r}")
    declared = optional_source_ref(served.derived_from, "derived_from")
    served_arch = _architecture(served_architecture, "served_architecture")
    if None not in (served_arch, artefact.architecture) and served_arch != artefact.architecture:
        return Compatibility(ARCHITECTURE_MISMATCH)
    if declared is None:
        return Compatibility(MISSING_SOURCE_DECLARATION)
    if artefact.training_source_ref is None:
        return Compatibility(MISSING_TRAINING_SOURCE)
    if artefact.training_source_ref != declared:
        return Compatibility(SOURCE_REF_MISMATCH)
    return Compatibility(COMPATIBLE)
