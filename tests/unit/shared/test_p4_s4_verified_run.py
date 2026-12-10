# component: m24_test_suite
# role: p4_s4_verified_run_contract_verification
# consumes: guardian/shared/verified_run.py, guardian/shared/llm_response.py,
#           guardian/shared/query_worker_hop.py, guardian/shared/atdp_logger.py
# produces: pytest_p4_s4_unit_results
# db_role: none

"""Phase 4 P4-S4: the verified-run contract, unit by unit.

- sampling: completion_body is unchanged without sampling and carries
  exactly the profile's fields and the seed with it; seeds are HERA's own,
  never llama.cpp's random-seed sentinel;
- the response keeps the evidence a run is classified on;
- classify() is pure, and each of its conditions fails on its own;
- persistence is the postcondition: the status classify() gave is what the
  one atomic session-file write stores, and a failed write leaves no run."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from guardian.shared import atdp_logger, verified_run
from guardian.shared.atdp_logger import ATDPTrajectoryLogger
from guardian.shared.constants import L_OBS_MAX_CHARS
from guardian.shared.llm_response import (
    SAMPLING_FIELDS,
    completion_body,
    completion_response,
    input_truncated,
)
from guardian.shared.model_host.identity import ModelIdentity, RuntimeIdentity, ServingConfig
from guardian.shared.model_host.provenance import ATDP_PROVENANCE_KEY, ExecutionProvenance
from guardian.shared.query_worker_hop import WorkerAnswer, log_worker_step, refuse_logged_run
from guardian.shared.runtime_build_identity import (
    COMPATIBLE,
    EXACT,
    MISMATCH,
    FingerprintMismatch,
    fingerprint_commit,
    fingerprint_reasons,
    identity_level,
)
from guardian.shared.verified_run import (
    RANDOM_SEED,
    UNVERIFIED,
    VERIFIED,
    WORKER_PROFILE,
    RunContext,
    WorkerRun,
    classify,
    classify_persisted,
    new_run,
    stamp_run,
)

TENANT, SESSION, USER = "tenant-a", "session-1", "user-1"
WEIGHTS = "a" * 64
MESSAGES = [{"role": "user", "content": "summarise this"}]


def provenance(weights=WEIGHTS, version="b11228", basis="verified", role="worker") -> dict:
    record = ExecutionProvenance(
        role="worker",
        requested_key="ornith-1.0-9b@q6_k",
        served_key="ornith-1.0-9b@q6_k",
        served_identity=ModelIdentity(weights),
        serving_configuration=ServingConfig(32768, "f16", "gen"),
        runtime=RuntimeIdentity("llama-server", version, None),
        weights_basis="verified",
    ).as_dict()
    return {**record, "weights_basis": basis, "role": role}


def response(**overrides):
    fields = {
        "content": "Albert Einstein developed it.",
        "request_sha256": "b" * 64,
        "input_truncated": False,
        "finish_reason": "stop",
        "runtime_fingerprint": "b11228-4364bf723",
        "reasoning_sha256": "c" * 64,
        "reasoning_chars": 2509,
    }
    return SimpleNamespace(**{**fields, **overrides})


def context(**overrides) -> RunContext:
    fields = {"tenant_id": TENANT, "session_id": SESSION, "authenticated": True, "committed": True}
    return RunContext(**{**fields, **overrides})


def stamped(run=None, prov=None, ctx=None, user=USER, **response_fields) -> dict:
    """A worker step's metadata as log_worker_step builds it."""
    metadata = {"model_id": "ornith-1.0-9b@q6_k", ATDP_PROVENANCE_KEY: prov or provenance()}
    return stamp_run(
        metadata, run or new_run(), response(**response_fields), user, ctx or context()
    )


# ------------------------------------------------------------------ sampling
def test_without_sampling_the_body_is_byte_for_byte_unchanged():
    expected = json.dumps({"model": "m", "messages": MESSAGES}).encode("utf-8")
    assert completion_body(MESSAGES, "m") == expected
    assert completion_body(MESSAGES, "m", None) == expected


def test_with_sampling_the_body_carries_exactly_the_profile_and_the_seed():
    run = WorkerRun("r", WORKER_PROFILE, 1234)
    body = json.loads(completion_body(MESSAGES, "m", run.request_fields()))
    assert body == {
        "model": "m",
        "messages": MESSAGES,
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.95,
        "min_p": 0.05,
        "seed": 1234,
    }
    assert set(run.request_fields()) == set(SAMPLING_FIELDS)
    assert run.sampling_record() == {"profile": "worker-default-v1", **run.request_fields()}


@pytest.mark.parametrize("length", [0, L_OBS_MAX_CHARS - 1, L_OBS_MAX_CHARS, L_OBS_MAX_CHARS + 1])
def test_input_truncated_and_the_body_make_the_same_boundary_decision(length):
    """Review #7: one truncation rule. input_truncated() is True exactly when
    completion_body cut the content."""
    messages = [{"role": "user", "content": "x" * length}, {"role": "user", "content": [1]}]
    sent = json.loads(completion_body(messages, "m"))["messages"]
    cut = sent[0]["content"] != messages[0]["content"]
    assert input_truncated(messages) is cut is (length > L_OBS_MAX_CHARS)
    assert len(sent[0]["content"]) == min(length, L_OBS_MAX_CHARS) and sent[1] == messages[1]


def test_a_field_outside_the_sampling_fields_is_refused():
    # P4-SEC F14: max_tokens, the output bound, is allowed now; n_predict
    # (llama-server's own name for it) still isn't.
    with pytest.raises(ValueError, match="n_predict"):
        completion_body(MESSAGES, "m", {"seed": 1, "n_predict": 10})


def test_seeds_are_heras_own_and_never_the_random_sentinel(monkeypatch):
    bounds = []

    def randbelow(n):
        bounds.append(n)
        return n - 1  # the largest seed it can give

    monkeypatch.setattr(verified_run.secrets, "randbelow", randbelow)
    run = new_run()
    assert bounds == [2**32 - 1] and run.seed == 2**32 - 2 != RANDOM_SEED == 4294967295


def test_each_new_run_has_its_own_run_id_and_seed():
    runs = [new_run() for _ in range(200)]
    assert len({r.run_id for r in runs}) == len({r.seed for r in runs}) == 200
    assert all(0 <= r.seed < RANDOM_SEED and r.profile == WORKER_PROFILE for r in runs)


def test_the_response_keeps_the_evidence_and_never_the_reasoning_text():
    body = completion_body(MESSAGES, "m", {"seed": 7})
    answer = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": "an answer", "reasoning_content": "private thoughts"},
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 9},
        "system_fingerprint": "b11228-4364bf723",
    }
    parsed = completion_response("m", "http://h", body, json.dumps(answer).encode(), 1.0)
    assert parsed.request_sha256 == hashlib.sha256(body).hexdigest()
    assert parsed.finish_reason == "stop" and parsed.runtime_fingerprint == "b11228-4364bf723"
    assert parsed.reasoning_sha256 == hashlib.sha256(b"private thoughts").hexdigest()
    assert parsed.reasoning_chars == len("private thoughts")
    assert "private thoughts" not in json.dumps(parsed.as_metadata_envelope())
    assert parsed.input_truncated is None  # not checked by this caller


# ------------------------------------------------------------ classification
def test_a_complete_record_is_verified_without_any_persistence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    metadata = stamped()
    assert classify(metadata, context()) == (VERIFIED, ())
    assert metadata["run"]["status"] == VERIFIED and metadata["run"]["reasons"] == []
    assert classify(metadata, context()) == classify(json.loads(json.dumps(metadata)), context())
    assert list(tmp_path.iterdir()) == []  # classify read and wrote nothing


def test_a_null_runtime_flavour_is_allowed_and_stays_unknown():
    metadata = stamped()
    assert metadata[ATDP_PROVENANCE_KEY]["runtime"]["runtime_flavour"] is None
    assert classify(metadata, context())[0] == VERIFIED


def _breaks(metadata, path, value):
    target = metadata
    for key in path[:-1]:
        target = target[key]
    if value is _DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return metadata


_DELETE = object()


@pytest.mark.parametrize(
    "path, value, reason",
    [
        ((ATDP_PROVENANCE_KEY,), _DELETE, "no_provenance"),  # V2
        ((ATDP_PROVENANCE_KEY, "served_identity"), {}, "invalid_provenance"),
        ((ATDP_PROVENANCE_KEY, "weights_basis"), "declared", "weights_not_verified"),
        ((ATDP_PROVENANCE_KEY, "runtime", "runtime_version"), None, "no_runtime_version"),
        (("sampling",), _DELETE, "no_sampling"),  # V3
        (("sampling", "profile"), "other", "unknown_sampling_profile"),
        (("sampling", "profile"), _DELETE, "unknown_sampling_profile"),
        (("sampling", "temperature"), 0.0, "sampling_mismatch"),
        (("sampling", "seed"), _DELETE, ("sampling_mismatch", "invalid_seed")),
        (("sampling", "seed"), "42", "invalid_seed"),
        (("sampling", "seed"), True, "invalid_seed"),
        (("sampling", "seed"), -1, "invalid_seed"),
        (("sampling", "seed"), 4294967295, "sentinel_seed"),
        (("run", "finish_reason"), "length", "not_stopped"),  # V4
        (("run", "input_truncated"), True, "input_truncated"),
        (("run", "input_truncated"), None, "input_truncated"),
        (("run", "output_truncated"), True, "output_truncated"),
        (("run", "run_id"), _DELETE, "no_run_id"),  # V5
        (("run", "run_id"), "not-a-uuid", "no_run_id"),
        (("run", "request_sha256"), None, "no_request_digest"),
        (("run", "tenant_id"), "tenant-b", "tenancy_mismatch"),  # V6
        (("run", "session_id"), "session-2", "tenancy_mismatch"),
        (("run", "user_id"), "", "no_user"),
        (("vram_lease_lost",), True, "resource_error"),  # V8
        (("run", "contract"), "p4-s4.v0", "unknown_contract"),
    ],
)
def test_each_condition_failing_alone_makes_the_run_unverified(path, value, reason):
    metadata = _breaks(stamped(), path, value)
    reasons = reason if isinstance(reason, tuple) else (reason,)
    assert classify(metadata, context()) == (UNVERIFIED, reasons)


def test_a_non_worker_role_is_unverified():  # V1 (from_dict refuses roles outside D-09)
    status, reasons = classify(
        _breaks(stamped(), (ATDP_PROVENANCE_KEY, "role"), "teacher"), context()
    )
    assert status == UNVERIFIED and reasons == ("invalid_provenance",)


@pytest.mark.parametrize(
    "turn, reason",
    [({"authenticated": False}, "unauthenticated"), ({"committed": False}, "not_committed")],
)
def test_the_turns_own_facts_v1_and_v7(turn, reason):
    assert classify(stamped(), context(**turn)) == (UNVERIFIED, (reason,))


def test_a_stamped_record_carries_the_failing_reasons_it_was_classified_with():
    metadata = stamped(finish_reason="length", content="x" * (L_OBS_MAX_CHARS + 1))
    assert metadata["run"]["status"] == UNVERIFIED
    assert metadata["run"]["reasons"] == ["not_stopped", "output_truncated"]


def test_a_stored_verified_status_never_overrides_failing_evidence():
    metadata = stamped(finish_reason="length")
    metadata["run"].update(status=VERIFIED, reasons=[])
    assert classify(metadata, context()) == (UNVERIFIED, ("not_stopped",))


def test_a_legacy_record_without_a_run_block_is_unverified_and_still_readable():
    legacy = {"metadata": {"model_id": "m", ATDP_PROVENANCE_KEY: provenance()}}
    assert classify_persisted(legacy, TENANT, SESSION) == (UNVERIFIED, ("no_run_record",))
    assert ExecutionProvenance.from_dict(legacy["metadata"][ATDP_PROVENANCE_KEY]).role == "worker"


def test_the_run_block_has_exactly_the_approved_fields():
    assert set(stamped()["run"]) == {
        "contract", "run_id", "status", "reasons", "tenant_id", "user_id", "session_id",
        "request_sha256", "prompt_template", "input_truncated", "output_truncated",
        "finish_reason", "runtime_fingerprint", "reasoning_sha256", "reasoning_chars",
    }  # fmt: skip


# ------------------------------------- the runtime fingerprint (exit-gate fix)
# P4-S6 review round one, #1: classify() verified a run whose fingerprint was
# missing or contradicted its runtime_version. V2 now applies P4-S6's one
# fingerprint rule (runtime_build_identity.fingerprint_commit).
FULL_COMMIT = "4364bf7232e65c34eca8d9500c5464389662de6b"


def _fingerprinted(fingerprint, version="b11228"):
    metadata = stamped(prov=provenance(version=version))
    if fingerprint is _DELETE:
        del metadata["run"]["runtime_fingerprint"]
    else:
        metadata["run"]["runtime_fingerprint"] = fingerprint
    return metadata


@pytest.mark.parametrize(
    "fingerprint", ["b11228-4364bf723", "b11228-4364bf7", "b11228-" + FULL_COMMIT]
)
def test_a_fingerprint_naming_the_recorded_version_keeps_the_run_verified(fingerprint):
    """On the pinned build at compatible level or better (Q21)."""
    assert classify(_fingerprinted(fingerprint), context()) == (VERIFIED, ())


@pytest.mark.parametrize(
    "fingerprint, reason",
    [
        ("b11228", "build_tag_only"),  # consistent, but no revision compared
        ("b11228-deadbee", "not_pinned_build"),  # another commit under the pinned tag
        ("b11228-0000000", "not_pinned_build"),
        ("b11228-4364bf723" + "b" * 31, "not_pinned_build"),  # a full commit contradicting the pin
    ],
)
def test_a_consistent_fingerprint_off_the_pinned_build_is_unverified(fingerprint, reason):
    """Q21 (the owner's decision, 2026-10-21): verified requires the pinned
    llama.cpp build at compatible level or better, not just consistency."""
    assert classify(_fingerprinted(fingerprint), context()) == (UNVERIFIED, (reason,))


def test_another_recorded_build_consistent_with_its_fingerprint_is_not_pinned():
    metadata = stamped(prov=provenance(version="b11300"), runtime_fingerprint="b11300-abcdef0")
    assert classify(metadata, context()) == (UNVERIFIED, ("not_pinned_build",))


@pytest.mark.parametrize("fingerprint", [_DELETE, None, "", 11228, ["b11228"]])
def test_a_run_without_a_usable_fingerprint_is_unverified(fingerprint):
    assert classify(_fingerprinted(fingerprint), context()) == (
        UNVERIFIED,
        ("no_runtime_fingerprint",),
    )


@pytest.mark.parametrize(
    "version, fingerprint",
    [
        ("b11228", "b11300-4364bf723"),  # the answer came from another build
        ("b11300", "b11228-4364bf723"),  # the host recorded another build
        ("b11228", "b112280-4364bf723"),
        ("b11228", "b1122"),
        ("b11228", "4364bf723"),
    ],
)
def test_a_fingerprint_contradicting_the_recorded_version_is_unverified(version, fingerprint):
    assert classify(_fingerprinted(fingerprint, version), context()) == (
        UNVERIFIED,
        ("fingerprint_mismatch",),
    )


@pytest.mark.parametrize(
    "fingerprint",
    [
        "b11228-",
        "b11228-abc",
        "b11228-4364BF723",
        "b11228-cuda",
        "b11228-4364bf72x",
        "b11228-" + "a" * 41,
        " b11228-4364bf723",
        "b11228-4364bf723 ",
    ],
)
def test_a_malformed_fingerprint_is_never_verified(fingerprint):
    """The same rule as identity_level's."""
    assert classify(_fingerprinted(fingerprint), context()) == (
        UNVERIFIED,
        ("fingerprint_mismatch",),
    )
    with pytest.raises(FingerprintMismatch):
        fingerprint_commit(fingerprint, "b11228")


def test_missing_and_contradictory_fingerprints_have_their_own_reasons():
    missing = classify(_fingerprinted(_DELETE), context())
    contradicted = classify(_fingerprinted("b11300-4364bf723"), context())
    assert missing[0] == contradicted[0] == UNVERIFIED and missing[1] != contradicted[1]


def test_a_compatible_fingerprint_verifies_the_run_but_never_exact_identity():
    """b11228's 9-digit commit: consistent, so V2 holds; compatible, not exact,
    for the pinned build (the level is identity_level's, not classify's)."""
    metadata = _fingerprinted("b11228-4364bf723")
    assert classify(metadata, context()) == (VERIFIED, ())
    level = identity_level("b11228", "b11228-4364bf723", "b11228", "4364bf723", FULL_COMMIT)
    assert level == COMPATIBLE != EXACT
    assert not {"runtime_identity_level", "runtime_identity_verified"} & set(metadata["run"])


def test_classify_now_requires_the_pinned_build():
    """Q21 replaced the old boundary (the expected build was
    checked only by the evidence writer): another commit under the pinned tag is
    consistent, a mismatch against the pin, and so unverified."""
    metadata = _fingerprinted("b11228-deadbee")
    assert classify(metadata, context()) == (UNVERIFIED, ("not_pinned_build",))
    level = identity_level("b11228", "b11228-deadbee", "b11228", "4364bf723", FULL_COMMIT)
    assert level == MISMATCH


def test_a_stored_verified_status_never_promotes_a_failing_fingerprint():
    for fingerprint, reason in (
        (_DELETE, "no_runtime_fingerprint"),
        ("b11300", "fingerprint_mismatch"),
    ):
        metadata = _fingerprinted(fingerprint)
        metadata["run"].update(status=VERIFIED, reasons=[])
        step = {"step_id": 0, "metadata": metadata}
        assert classify_persisted(step, TENANT, SESSION) == (UNVERIFIED, (reason,))


def test_the_fingerprint_alone_never_verifies_a_run():
    """Every other condition still holds: a good fingerprint with a failing
    one is unverified, and the reasons add up."""
    metadata = stamped(finish_reason="length")
    assert metadata["run"]["runtime_fingerprint"] == "b11228-4364bf723"
    assert classify(metadata, context()) == (UNVERIFIED, ("not_stopped",))
    both = _fingerprinted("b11300-4364bf723")
    both["run"]["finish_reason"] = "length"
    both["sampling"]["seed"] = RANDOM_SEED
    assert classify(both, context(authenticated=False)) == (
        UNVERIFIED,
        ("unauthenticated", "fingerprint_mismatch", "sentinel_seed", "not_stopped"),
    )


def test_a_stamped_run_records_the_fingerprint_refusal():
    metadata = stamped(runtime_fingerprint=None)
    assert metadata["run"]["status"] == UNVERIFIED
    assert metadata["run"]["reasons"] == ["no_runtime_fingerprint"]


@pytest.mark.parametrize(
    "path, value, reason",
    [
        ((ATDP_PROVENANCE_KEY,), _DELETE, "no_provenance"),
        ((ATDP_PROVENANCE_KEY, "weights_basis"), "declared", "weights_not_verified"),
        ((ATDP_PROVENANCE_KEY, "served_identity"), {}, "invalid_provenance"),
    ],
)
def test_a_missing_fingerprint_is_reported_even_when_the_provenance_fails(path, value, reason):
    """Review #5: the reasons accumulate. A contradiction can't be judged
    without the record's runtime_version, so only absence is reported."""
    missing = _breaks(_fingerprinted(_DELETE), path, value)
    assert classify(missing, context()) == (UNVERIFIED, (reason, "no_runtime_fingerprint"))
    contradicted = _breaks(_fingerprinted("b11300-4364bf723"), path, value)
    assert classify(contradicted, context()) == (UNVERIFIED, (reason,))


@pytest.mark.parametrize(
    "fingerprint, reasons",
    [
        ("b11228-4364bf723", ["no_runtime_version"]),
        ("b11228", ["no_runtime_version"]),
        ("b11300-4364bf723", ["no_runtime_version"]),
        ("b11228-cuda", ["no_runtime_version"]),
        (None, ["no_runtime_version", "no_runtime_fingerprint"]),
        ("", ["no_runtime_version", "no_runtime_fingerprint"]),
        (7, ["no_runtime_version", "no_runtime_fingerprint"]),
    ],
)
def test_the_helper_never_passes_without_a_version(fingerprint, reasons):
    """Medium review #6: fail-closed. Without a version nothing is compared,
    so no fingerprint, however well formed, gives an empty result."""
    assert fingerprint_reasons(fingerprint, None) == reasons


@pytest.mark.parametrize(
    "fingerprint, reasons",
    [
        ("b11228-4364bf723", ("no_runtime_version",)),
        (_DELETE, ("no_runtime_version", "no_runtime_fingerprint")),
    ],
)
def test_a_valid_record_without_a_version_gets_its_reasons_from_the_helper(fingerprint, reasons):
    """A record that parses but names no runtime_version: classify() gives
    the helper's reasons, each once."""
    metadata = _fingerprinted(fingerprint, version=None)
    assert classify(metadata, context()) == (UNVERIFIED, reasons)


@pytest.mark.parametrize(
    "path, value",
    [((ATDP_PROVENANCE_KEY,), _DELETE), ((ATDP_PROVENANCE_KEY, "served_identity"), {})],
)
def test_a_failed_record_never_reports_a_missing_version(path, value):
    """No no_runtime_version for a record that isn't there or doesn't parse:
    only the missing fingerprint is added."""
    reasons = classify(_breaks(_fingerprinted(_DELETE), path, value), context())[1]
    assert "no_runtime_version" not in reasons and reasons[-1] == "no_runtime_fingerprint"


# --------------------------------------------------------------- persistence
def _answer(run=None, **response_fields):
    fields = {"model_id": "ornith-1.0-9b@q6_k", "provenance": None, "vram_lease_lost": False}
    fields.update(prompt_tokens=3, completion_tokens=2, latency_ms=1.0, provenance_hash="h")
    fields.update(base_url="http://host", timestamp="t")
    llm = response(**response_fields)
    envelope = {"model_id": fields["model_id"], ATDP_PROVENANCE_KEY: provenance()}
    llm.as_metadata_envelope = lambda: dict(envelope)
    for name, value in fields.items():
        setattr(llm, name, value)
    return WorkerAnswer(llm, run or new_run())


class _Proxy:
    def __init__(self):
        self.calls = []

    def intercept_step(self, **kwargs):
        self.calls.append(kwargs)


def _log(storage, answer, **turn):
    logger = ATDPTrajectoryLogger(SESSION, TENANT, storage_dir=storage)
    turn = {"authenticated": True, "committed": True, **turn}
    return log_worker_step(answer, logger, _Proxy(), USER, "q", 0, ["summarize"], **turn)


def _persisted(storage):
    logger = ATDPTrajectoryLogger(SESSION, TENANT, storage_dir=storage)
    return [logger.get_step(i) for i in range(logger.step_count)]


def test_a_successful_write_persists_the_status_classify_gave(tmp_path):
    step = _log(tmp_path, _answer())
    [saved] = _persisted(tmp_path)
    assert saved == step and saved["metadata"]["run"]["status"] == VERIFIED
    assert classify_persisted(saved, TENANT, SESSION) == (VERIFIED, ())
    assert saved["metadata"]["run"]["user_id"] == USER


def test_the_turn_facts_must_be_stated(tmp_path):
    """Review round two, #8: no default for V1 / V7."""
    logger = ATDPTrajectoryLogger(SESSION, TENANT, storage_dir=tmp_path)
    with pytest.raises(TypeError):
        log_worker_step(_answer(), logger, _Proxy(), USER, "q", 0, ["summarize"])
    with pytest.raises(TypeError):  # keyword-only
        log_worker_step(_answer(), logger, _Proxy(), USER, "q", 0, ["summarize"], True, True)
    assert _persisted(tmp_path) == []


@pytest.mark.parametrize(
    "turn, stored",
    [
        ({"authenticated": False}, ["unauthenticated"]),
        ({"committed": False}, ["not_committed"]),
        ({"authenticated": False, "committed": False}, ["unauthenticated", "not_committed"]),
    ],
)
def test_a_stored_unverified_status_is_never_re_derived_as_verified(tmp_path, turn, stored):
    """Review round two, #3: the record doesn't hold V1 / V7, so reading it
    back keeps the status stored at log time; a stored status can only
    make a run stricter."""
    step = _log(tmp_path, _answer(), **turn)
    assert step["metadata"]["run"]["status"] == UNVERIFIED
    assert step["metadata"]["run"]["reasons"] == stored
    assert classify_persisted(step, TENANT, SESSION) == (UNVERIFIED, ("stored_unverified", *stored))


def test_a_failed_write_leaves_no_run_and_no_temporary_record(tmp_path, monkeypatch):
    def refuse(*args):
        raise OSError("disk full")

    monkeypatch.setattr(atdp_logger.os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        _log(tmp_path, _answer())
    monkeypatch.undo()
    assert _persisted(tmp_path) == [] and list(tmp_path.iterdir()) == []


def test_a_run_id_already_in_the_session_is_refused_before_anything_is_written(tmp_path):
    answer = _answer()
    _log(tmp_path, answer)
    proxy = _Proxy()
    logger = ATDPTrajectoryLogger(SESSION, TENANT, storage_dir=tmp_path)
    with pytest.raises(ValueError, match="already logged"):
        log_worker_step(
            answer, logger, proxy, USER, "q", 0, ["summarize"], authenticated=True, committed=True
        )
    assert len(_persisted(tmp_path)) == 1 and proxy.calls == []


def test_the_duplicate_check_reads_only_the_run_ids(tmp_path, monkeypatch):
    """Review #9: no step is copied (get_step / to_dict) to find a run_id."""
    answer = _answer()
    _log(tmp_path, answer)
    logger = ATDPTrajectoryLogger(SESSION, TENANT, storage_dir=tmp_path)

    def copied(*args):
        raise AssertionError("a whole step was copied")

    monkeypatch.setattr(ATDPTrajectoryLogger, "get_step", copied)
    monkeypatch.setattr(atdp_logger.ATDPStep, "to_dict", copied)
    with pytest.raises(ValueError, match="already logged"):
        refuse_logged_run(logger, answer.run)
    refuse_logged_run(logger, new_run())  # a new run passes
    assert logger.metadata_values("run")[0]["run_id"] == answer.run.run_id
