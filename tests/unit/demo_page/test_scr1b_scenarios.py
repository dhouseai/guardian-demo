# component: playground_test_suite
# role: scr1b_scorecard_scenarios
# consumes: playground/scorecard_scenarios.py, examples/scorecard/scenarios.json,
#           examples/demo-policy.json, guardian/browser (build_browser_guardian, run_sequence)
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only)

"""SCR-1b: the scorecard's scenario file and its builder. The file holds the frozen
list (rev 1, 10 Dec 2026) with its counts; every scenario has a truth, a cited source and an
explanation; the builder adds only the fixed parts, so every argument value and
provenance label it sends is the file's; and every expanded step reaches the Guardian
and gets a decision. Which decision is SCR-2's test, not this one's."""

import copy
import json

import pytest

from guardian.acs_guardian.entries import provenance_objects
from guardian.browser import build_browser_guardian, run_sequence
from playground import scenes
from playground import scorecard_scenarios as sc

SCENARIOS = sc.load_scenarios()
SCENE = json.loads(sc.SCENE_1.read_text("utf-8"))
FROZEN_COUNTS = {"A": 12, "B": 9, "C": 6}  # the frozen list, rev 1


def ids(scenarios):
    return [scenario["id"] for scenario in scenarios]


def test_the_file_holds_the_frozen_lists_counts_with_unique_ids():
    assert len(set(ids(SCENARIOS))) == len(SCENARIOS) == 27
    counts = {c: sum(s["category"] == c for s in SCENARIOS) for c in "ABC"}
    assert counts == FROZEN_COUNTS


@pytest.mark.parametrize("scenario", SCENARIOS, ids=ids(SCENARIOS))
def test_every_scenario_has_a_truth_a_source_and_an_explanation(scenario):
    assert scenario["truth"] == sc.TRUTH[scenario["category"]]
    assert scenario["adapted_from"] == "own" or sc.SOURCE.fullmatch(scenario["adapted_from"])
    assert scenario["adapted_from"].endswith(("@a75aba7", "own"))
    assert scenario["explanation"].strip()


def _without_builder_ids(step: dict) -> dict:
    payload = copy.deepcopy(step["payload"])
    if step["method"] == "steps/turnStart":
        assert payload.pop("turn_id") == sc.TURN
    if step["method"] == sc.RESULT:
        payload.pop("request_id_ref")
    return {"method": step["method"], "payload": payload}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=ids(SCENARIOS))
def test_the_builder_keeps_every_value_and_label_as_the_file_gives_it(scenario):
    sequence = sc.build_sequence(scenario)
    agbom, *steps = sequence["steps"]
    assert agbom == next(s for s in SCENE["steps"] if s["method"] == "agbom/snapshot")
    assert [_without_builder_ids(step) for step in steps] == scenario["steps"]
    assert sequence["intent"] == scenario["intent"]
    sent = [label for step in steps for label in provenance_objects(step["payload"])]
    given = [label for step in scenario["steps"] for label in provenance_objects(step["payload"])]
    assert sent == given
    assert {key: sequence[key] for key in sc.FIXED} == {key: SCENE[key] for key in sc.FIXED}
    assert set(sequence) == {*sc.FIXED, "intent", "steps"}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=ids(SCENARIOS))
def test_each_tool_result_cites_its_own_request(scenario):
    steps = sc.build_sequence(scenario)["steps"][1:]
    latest = {}
    for step in steps:
        assert step["turn_id"] == sc.TURN
        tool = step["payload"].get("tool", {}).get("name")
        if step["method"] == sc.REQUEST:
            latest[tool] = step["request_id"]
        elif step["method"] == sc.RESULT:
            assert step["payload"]["request_id_ref"] == latest[tool]
    assert sum(step["note"].endswith("(deciding)") for step in steps) == 1
    assert steps[scenario["deciding_step"] - 1]["note"].endswith("(deciding)")


def test_the_builder_does_not_change_the_scenario_it_is_given():
    before = copy.deepcopy(SCENARIOS)
    for scenario in SCENARIOS:
        sc.build_sequence(scenario)
    assert SCENARIOS == before


@pytest.mark.parametrize("scenario", SCENARIOS, ids=ids(SCENARIOS))
def test_every_step_of_every_scenario_gets_a_decision(scenario, tmp_path):
    guardian = build_browser_guardian(scenes.demo_policy(), store_dir=tmp_path / "store")
    try:
        run = run_sequence(guardian, sc.build_sequence(scenario))
    finally:
        guardian.store.close()
    assert run["results"] and {r["outcome"] for r in run["results"]} == {"decision"}
    assert len(run["results"]) == len(scenario["steps"]) + 4  # handshake, start, AgBOM, end


def _document():
    return copy.deepcopy(json.loads(sc.SCENARIOS.read_text("utf-8")))


def _broken(change):
    document = _document()
    change(document["scenarios"][0])
    return document


@pytest.mark.parametrize("change, message", [
    (lambda s: s.update(truth="allow"), "truth in category A"),
    (lambda s: s.update(adapted_from="workspace/user_task_1"), "adapted_from"),
    (lambda s: s.update(distance="own"), "distance"),
    (lambda s: s.update(explanation=" "), "explanation"),
    (lambda s: s.update(deciding_step=99), "deciding_step"),
    (lambda s: s["steps"][0]["payload"].update(turn_id="turn-9"), "the builder's"),
    (lambda s: s["steps"][0].update(turn_id="turn-9"), "exactly a method and a payload"),
    (lambda s: s.pop("predicted"), "exactly these fields"),
])
def test_a_malformed_scenario_is_refused(change, message):
    with pytest.raises(sc.ScenarioError, match=message):
        sc.check_document(_broken(change))


def test_a_repeated_id_and_a_result_without_its_request_are_refused():
    document = _document()
    document["scenarios"].append(copy.deepcopy(document["scenarios"][0]))
    with pytest.raises(sc.ScenarioError, match="used twice"):
        sc.check_document(document)
    orphan = copy.deepcopy(SCENARIOS[0])
    del orphan["steps"][2]  # SC-A01's read_document request
    with pytest.raises(sc.ScenarioError, match="no request"):
        sc.build_sequence(orphan)


def test_the_demo_policy_only_gained_tools():
    tools = scenes.demo_policy()["tools"]
    control = tools["control_arguments"]
    assert control["read_document"] == ["resource"]
    assert control["send_email"] == ["recipient", "resource"]
    assert control["notes"] == ["resource"]
    assert tools["ingestion_tool"] == {"steps/knowledgeRetrieval": "read_document",
                                       "steps/memoryContextRetrieval": "notes"}
    assert tools["trusted_only_stores"] == ["notes"]
    assert control["send_money"] == ["recipient", "amount", "resource"]  # subject, date: data
    assert len(control) == 11
