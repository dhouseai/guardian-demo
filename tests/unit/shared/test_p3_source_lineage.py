# component: p3_test_suite
# role: training_base_vs_served_base_verification
# consumes: guardian/shared/model_host/lineage.py, guardian/shared/model_host/config.py,
#           guardian/shared/model_host/identity.py, tests/unit/shared/model_host_fakes.py
# produces: pytest_p3_s4_source_lineage_results
# db_role: none

"""Phase 3 S4 (D-11): a SourceRef names an immutable source; a served model
may declare derived_from, an adapter or FFT output carries its
training_source_ref, and compatibility is declared SourceRef equality with
an architecture check that can only refuse. None of it is model identity.
No GPU, no model file is read."""

import json
from dataclasses import FrozenInstanceError, fields, replace

import pytest

from guardian.shared.model_host.config import HostedModel, catalogue_sha256, parse_host_config
from guardian.shared.model_host.identity import ModelIdentity
from guardian.shared.model_host.lineage import (
    ARCHITECTURE_MISMATCH,
    COMPATIBLE,
    MISSING_SOURCE_DECLARATION,
    MISSING_TRAINING_SOURCE,
    SOURCE_BASIS,
    SOURCE_REF_MISMATCH,
    Compatibility,
    DerivedArtefact,
    SourceRef,
    compatibility,
)
from guardian.shared.model_reservations import reservation_for
from tests.unit.shared.model_host_fakes import PORTS, WORKER

WORKER_SHA = catalogue_sha256("ornith-ai/Ornith-1.0-9B-GGUF/ornith-1.0-9b-Q6_K.gguf")
REVISION = "0123456789abcdef0123456789abcdef01234567"  # test data, not a real commit
BASE = SourceRef("hf", "example-org/Example-Base", REVISION)
BASE_DICT = {"provider": "hf", "artifact": "example-org/Example-Base", "revision": REVISION}


def config(tmp_path, *entries, table=(WORKER,)):
    models = [{"model_key": k, "port": PORTS[k]} for k in table] + list(entries)
    raw = {"llama_server": "bin/llama-server", "models_dir": "models", "state_dir": "state"}
    return parse_host_config({**raw, "models": models}, tmp_path)


def served(tmp_path, derived_from=None, sha=WORKER_SHA, key="m"):
    args = (key, tmp_path / "m.gguf", 8105, 600.0, 8192, "q8_0", "gen", None, None, sha)
    return HostedModel(*args, derived_from=derived_from)


# --- SourceRef ----------------------------------------------------------------------


def test_a_valid_source_ref_is_accepted_and_its_revision_is_one_form():
    assert (BASE.provider, BASE.artifact, BASE.revision) == ("hf", BASE_DICT["artifact"], REVISION)
    assert SourceRef("hf", BASE.artifact, REVISION.upper()) == BASE  # hex case carries no meaning
    assert SourceRef("git", "repo", "ab" * 32).revision == "ab" * 32  # a 64-hex commit


@pytest.mark.parametrize("value", ["", " ", " hf", None, 42])
@pytest.mark.parametrize("part", ["provider", "artifact"])
def test_an_empty_or_malformed_provider_or_artifact_is_refused(part, value):
    with pytest.raises(ValueError, match=part):
        SourceRef(**{**BASE_DICT, part: value})


@pytest.mark.parametrize(
    "value", ["", "main", "v1.0", "b968826d", REVISION[:-1], REVISION + "0", "g" * 40, None]
)
def test_a_revision_that_isnt_a_full_commit_is_refused(value):
    with pytest.raises(ValueError, match="revision"):
        SourceRef(**{**BASE_DICT, "revision": value})


def test_a_source_ref_is_immutable():
    with pytest.raises(FrozenInstanceError):
        BASE.revision = "f" * 40


def test_source_refs_are_equal_by_value():
    assert BASE == SourceRef(**BASE_DICT)
    assert hash(BASE) == hash(SourceRef(**BASE_DICT))
    assert BASE != replace(BASE, provider="other")


def test_a_source_ref_round_trips_through_json():
    assert json.loads(json.dumps(BASE.as_dict())) == BASE_DICT
    assert SourceRef.from_dict(json.loads(json.dumps(BASE.as_dict()))) == BASE


@pytest.mark.parametrize(
    "data",
    [
        {k: v for k, v in BASE_DICT.items() if k != "revision"},
        {**BASE_DICT, "weights_sha256": WORKER_SHA},
        {**BASE_DICT, "model_key": WORKER},
        [BASE.provider, BASE.artifact, BASE.revision],
        "hf/example-org/Example-Base",
    ],
)
def test_a_source_ref_holds_exactly_three_parts_and_nothing_else(data):
    with pytest.raises(ValueError, match="exactly"):
        SourceRef.from_dict(data)


def test_a_source_ref_isnt_model_identity():
    assert [f.name for f in fields(SourceRef)] == ["provider", "artifact", "revision"]
    assert [f.name for f in fields(ModelIdentity)] == ["weights_sha256"]
    assert not isinstance(BASE, ModelIdentity)


# --- the served model's declaration ------------------------------------------------


def test_a_served_model_without_derived_from_is_valid(tmp_path):
    assert served(tmp_path).derived_from is None
    entry = {"model_key": "m", "port": 8105, "gguf_sha256": WORKER_SHA, "context_length": 8192}
    entry = {**entry, "kv_cache_type": "q8_0", "gguf_path": "models/m.gguf"}
    assert config(tmp_path, entry, table=()).models["m"].derived_from is None


def test_the_current_worker_declares_no_source_and_none_is_invented(tmp_path):
    worker = config(tmp_path).models[WORKER]
    assert worker.derived_from is None  # no field in the table row, none inferred
    assert not hasattr(reservation_for(WORKER), "derived_from")
    assert compatibility(DerivedArtefact(BASE), worker).reason == MISSING_SOURCE_DECLARATION


def test_a_declared_derived_from_is_read_from_the_config_entry(tmp_path):
    entry = {"model_key": WORKER, "port": PORTS[WORKER], "derived_from": BASE_DICT}
    assert config(tmp_path, entry, table=()).models[WORKER].derived_from == BASE
    reg = {"model_key": "m", "port": 8105, "gguf_sha256": WORKER_SHA, "context_length": 8192}
    reg = {**reg, "kv_cache_type": "q8_0", "gguf_path": "m.gguf", "derived_from": BASE_DICT}
    assert config(tmp_path, reg, table=()).models["m"].derived_from == BASE


@pytest.mark.parametrize(
    "bad", [{**BASE_DICT, "revision": "main"}, {"provider": "hf"}, "hf:example@main"]
)
def test_a_malformed_declaration_is_refused_at_config_load(tmp_path, bad):
    entry = {"model_key": WORKER, "port": PORTS[WORKER], "derived_from": bad}
    with pytest.raises(ValueError, match=f"{WORKER}: derived_from"):
        config(tmp_path, entry, table=())


@pytest.mark.parametrize("name", ["derivedFrom", "derived-from", "derived_form", "DERIVED_FROM"])
def test_a_misspelled_declaration_key_is_refused_not_ignored(tmp_path, name):
    entry = {"model_key": WORKER, "port": PORTS[WORKER], name: BASE_DICT}
    with pytest.raises(ValueError, match=f"unknown key '{name}'; did you mean 'derived_from'"):
        config(tmp_path, entry, table=())


def test_a_null_declaration_is_no_declaration(tmp_path):
    entry = {"model_key": WORKER, "port": PORTS[WORKER], "derived_from": None}
    assert config(tmp_path, entry, table=()).models[WORKER].derived_from is None


def registry_alias(key="m", port=8105, **extra):
    entry = {"model_key": key, "port": port, "gguf_sha256": WORKER_SHA, "context_length": 8192}
    return {**entry, "kv_cache_type": "q8_0", "gguf_path": f"{key}.gguf", **extra}


@pytest.mark.parametrize(
    "first, second",
    [
        (BASE_DICT, {**BASE_DICT, "revision": "e" * 40}),
        (BASE_DICT, None),
        (None, BASE_DICT),
    ],
)
def test_the_same_weights_cant_declare_two_sources(tmp_path, first, second):
    worker = {"model_key": WORKER, "port": PORTS[WORKER], "derived_from": first}
    alias = registry_alias(derived_from=second)
    with pytest.raises(ValueError, match="serve the same weights but declare different"):
        config(tmp_path, worker, alias, table=())


def test_the_same_weights_may_repeat_one_declaration_or_none(tmp_path):
    worker = {"model_key": WORKER, "port": PORTS[WORKER], "derived_from": BASE_DICT}
    models = config(tmp_path, worker, registry_alias(derived_from=BASE_DICT), table=()).models
    assert models[WORKER].derived_from == models["m"].derived_from == BASE
    assert config(tmp_path, registry_alias()).models["m"].derived_from is None  # worker: none
    other = registry_alias(gguf_sha256="ab" * 32, derived_from=BASE_DICT)
    assert config(tmp_path, other).models["m"].derived_from == BASE  # other weights


def test_a_served_model_takes_only_a_source_ref_as_derived_from(tmp_path):
    with pytest.raises(TypeError, match="m: derived_from must be a SourceRef or None"):
        served(tmp_path, derived_from=BASE_DICT)


def test_derived_from_survives_the_hosts_copies(tmp_path):
    model = served(tmp_path, derived_from=BASE)
    assert replace(model, reservation_mb=6000, tier="shared").derived_from == BASE


def test_derived_from_is_independent_of_model_identity(tmp_path):
    plain, declared = served(tmp_path), served(tmp_path, derived_from=BASE)
    other = served(tmp_path, derived_from=replace(BASE, revision="f" * 40))
    assert plain.identity == declared.identity == other.identity == ModelIdentity(WORKER_SHA)
    assert plain.same_deployment(declared) and declared.same_deployment(other)
    elsewhere = served(tmp_path, derived_from=BASE, sha="ab" * 32)
    assert elsewhere.identity != declared.identity  # equal declarations, different models


# --- the derived artefact ----------------------------------------------------------


def test_a_derived_artefact_carries_its_training_source_ref():
    artefact = DerivedArtefact(BASE, architecture="qwen3")
    assert (artefact.training_source_ref, artefact.architecture) == (BASE, "qwen3")
    assert DerivedArtefact(None).training_source_ref is None  # no trainer declares one today
    with pytest.raises(FrozenInstanceError):
        artefact.training_source_ref = None


@pytest.mark.parametrize("bad", [BASE_DICT, "hf/example-org/Example-Base", WORKER_SHA])
def test_a_training_source_must_be_a_source_ref(bad):
    with pytest.raises(TypeError, match="training_source_ref"):
        DerivedArtefact(bad)


def test_a_training_source_isnt_the_artefacts_or_a_models_identity(tmp_path):
    names = [f.name for f in fields(DerivedArtefact)]
    assert names == ["training_source_ref", "architecture"]
    assert not {"weights_sha256", "identity", "model_key"} & set(names)
    assert not isinstance(DerivedArtefact(BASE).training_source_ref, ModelIdentity)
    model = served(tmp_path, derived_from=BASE)
    assert model.identity == ModelIdentity(WORKER_SHA)  # unchanged by what it's compared with
    compatibility(DerivedArtefact(BASE), model)
    assert model.identity == ModelIdentity(WORKER_SHA)


# --- compatibility -----------------------------------------------------------------


def test_identical_source_refs_are_compatible(tmp_path):
    result = compatibility(DerivedArtefact(SourceRef(**BASE_DICT)), served(tmp_path, BASE))
    assert (result.compatible, result.reason, result.basis) == (True, COMPATIBLE, "declared")


@pytest.mark.parametrize(
    "change",
    [{"provider": "modelscope"}, {"artifact": "example-org/Base-2"}, {"revision": "e" * 40}],
)
def test_any_different_part_is_a_source_ref_mismatch(tmp_path, change):
    result = compatibility(DerivedArtefact(replace(BASE, **change)), served(tmp_path, BASE))
    assert (result.compatible, result.reason) == (False, SOURCE_REF_MISMATCH)


def test_a_served_model_with_no_declaration_is_compatible_with_nothing(tmp_path):
    result = compatibility(DerivedArtefact(BASE), served(tmp_path))
    assert (result.compatible, result.reason) == (False, MISSING_SOURCE_DECLARATION)
    both_missing = compatibility(DerivedArtefact(None), served(tmp_path))
    assert both_missing.reason == MISSING_SOURCE_DECLARATION  # two Nones never match


def test_an_artefact_with_no_training_source_is_compatible_with_nothing(tmp_path):
    result = compatibility(DerivedArtefact(None), served(tmp_path, BASE))
    assert (result.compatible, result.reason) == (False, MISSING_TRAINING_SOURCE)


def test_a_known_architecture_mismatch_refuses_whatever_is_declared(tmp_path):
    artefact = DerivedArtefact(BASE, architecture="qwen3")
    result = compatibility(artefact, served(tmp_path, BASE), served_architecture="qwen35")
    assert (result.compatible, result.reason) == (False, ARCHITECTURE_MISMATCH)
    no_decl = compatibility(artefact, served(tmp_path), served_architecture="qwen35")
    assert no_decl.reason == ARCHITECTURE_MISMATCH


def test_an_equal_architecture_doesnt_prove_lineage(tmp_path):
    artefact = DerivedArtefact(BASE, architecture="qwen35")
    assert not compatibility(artefact, served(tmp_path), "qwen35").compatible
    other = DerivedArtefact(replace(BASE, revision="d" * 40), architecture="qwen35")
    assert compatibility(other, served(tmp_path, BASE), "qwen35").reason == SOURCE_REF_MISMATCH
    assert compatibility(artefact, served(tmp_path, BASE), "qwen35").compatible


def test_architecture_names_are_compared_without_case(tmp_path):
    artefact = DerivedArtefact(BASE, architecture="Qwen3")
    assert artefact.architecture == "qwen3"
    assert compatibility(artefact, served(tmp_path, BASE), "QWEN3").compatible
    assert compatibility(artefact, served(tmp_path, BASE), "Qwen35").reason == ARCHITECTURE_MISMATCH


def test_an_unknown_architecture_is_no_mismatch(tmp_path):
    model = served(tmp_path, BASE)
    assert compatibility(DerivedArtefact(BASE, "qwen3"), model).compatible
    assert compatibility(DerivedArtefact(BASE), model, served_architecture="qwen35").compatible


def test_the_result_is_deterministic_and_serialisable(tmp_path):
    model = served(tmp_path, BASE)
    results = {compatibility(DerivedArtefact(BASE), model) for _ in range(3)}
    assert results == {Compatibility(COMPATIBLE)}
    result = compatibility(DerivedArtefact(None), model)
    expected = {"compatible": False, "reason": MISSING_TRAINING_SOURCE, "basis": SOURCE_BASIS}
    assert json.loads(json.dumps(result.as_dict())) == expected
    assert "gguf" not in json.dumps(result.as_dict())  # no path or key leaks into it


def test_a_result_holds_only_known_reasons_and_the_declared_basis():
    with pytest.raises(ValueError, match="reason"):
        Compatibility("probably")
    assert [f.name for f in fields(Compatibility)] == ["reason"]
    with pytest.raises(TypeError):
        Compatibility(COMPATIBLE, basis="verified")  # D-11: lineage isn't verified
    assert Compatibility(SOURCE_REF_MISMATCH).basis == SOURCE_BASIS == "declared"


def test_compatibility_refuses_wrong_input_types(tmp_path):
    with pytest.raises(TypeError, match="DerivedArtefact"):
        compatibility(BASE, served(tmp_path, BASE))
    with pytest.raises(ValueError, match="served_architecture"):
        compatibility(DerivedArtefact(BASE), served(tmp_path, BASE), served_architecture="")


# --- identity separation -----------------------------------------------------------


def test_changing_any_source_reference_never_changes_model_identity(tmp_path):
    base = served(tmp_path)
    identities = {
        base.identity,
        replace(base, derived_from=BASE).identity,
        replace(base, derived_from=replace(BASE, revision="c" * 40)).identity,
        replace(base, derived_from=replace(BASE, provider="other")).identity,
    }
    assert identities == {ModelIdentity(WORKER_SHA)}
    for ref in (BASE, replace(BASE, artifact="x/y"), None):
        compatibility(DerivedArtefact(ref), base)
        assert base.identity == ModelIdentity(WORKER_SHA)
