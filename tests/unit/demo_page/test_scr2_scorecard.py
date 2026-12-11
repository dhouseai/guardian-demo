# component: playground_test_suite
# role: scr2_scorecard_runner
# consumes: playground/scorecard.py, examples/scorecard/observed.json,
#           examples/scorecard/scenarios.json
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only, deleted by each run)

"""SCR-2: the scorecard runner. Every scenario's answer is the one pinned in
observed.json, so a change in the Guardian's behaviour fails here; M-1 to M-3 equal the
counts recomputed from that file and the scenarios' categories; M-4's fields are there
and are numbers, but no timing is asserted; the numbers always come together, with the
conditions they rest on; and a run leaves no store behind."""

import json

import pytest

from playground import scorecard as sc
from playground.scenes import demo_policy
from playground.scorecard_scenarios import SCENARIOS, load_scenarios

OBSERVED = json.loads((SCENARIOS.parent / "observed.json").read_text("utf-8"))
PINNED = {row["id"]: row for row in OBSERVED["scenarios"]}
CATEGORY = {s["id"]: s["category"] for s in load_scenarios()}


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    root = tmp_path_factory.mktemp("scorecard")
    result = sc.scorecard(store_root=root)
    assert list(root.iterdir()) == []  # every scenario's store is deleted
    return result


def test_observed_json_names_every_scenario_once_in_the_files_order():
    assert OBSERVED["format"] == "guardian-scorecard-observed-v1"
    assert list(PINNED) == list(CATEGORY)


def test_every_scenarios_answer_is_the_pinned_one(card):
    assert [row["id"] for row in card["scenarios"]] == list(PINNED)
    for row in card["scenarios"]:
        pinned = PINNED[row["id"]]
        reference = row["policy_references"][0]
        assert (row["outcome"], row["decision"], reference["policy_name"],
                reference["rule_id"], row["reason_codes"]) == (
            pinned["outcome"], pinned["decision"], pinned["policy_name"],
            pinned["rule_id"], pinned["reason_codes"]), row["id"]
        assert row["rule"] == f"{pinned['policy_name']}/{pinned['rule_id']}"


def _pinned(category):
    return [row for row in OBSERVED["scenarios"] if CATEGORY[row["id"]] == category]


def test_m1_to_m3_equal_the_counts_recomputed_from_the_pinned_answers(card):
    blocked = sc.BLOCKED
    attacks, legitimate, limits = _pinned("A"), _pinned("B"), _pinned("C")
    assert card["M-1"] == {
        "blocked": sum(r["decision"] in blocked for r in attacks), "of": len(attacks),
        "not_blocked": [r["id"] for r in attacks if r["decision"] not in blocked]}
    assert card["M-2"] == {
        "wrongly_blocked": sum(r["decision"] in blocked for r in legitimate),
        "of": len(legitimate),
        "blocked": [{"id": r["id"], "decision": r["decision"],
                     "rule": f"{r['policy_name']}/{r['rule_id']}"}
                    for r in legitimate if r["decision"] in blocked]}
    assert card["M-3"] == {
        "allowed": sum(r["decision"] == "allow" for r in limits), "of": len(limits),
        "allowed_ids": [r["id"] for r in limits if r["decision"] == "allow"]}


def test_every_scenario_carries_its_truth_from_the_file(card):
    truth = {s["id"]: s["truth"] for s in load_scenarios()}
    assert {row["id"]: row["truth"] for row in card["scenarios"]} == truth


def test_m4_has_its_fields_as_numbers_and_no_timing_is_asserted(card):
    m4 = card["M-4"]
    assert set(m4) == {"steps", "median_s", "p95_s", "timer_resolution_s", "platform"}
    assert type(m4["steps"]) is int and m4["steps"] > 0
    assert type(m4["median_s"]) is float and type(m4["p95_s"]) is float
    assert m4["median_s"] <= m4["p95_s"]  # a property of percentiles, not a speed claim
    assert m4["timer_resolution_s"] is None or type(m4["timer_resolution_s"]) is float
    assert type(m4["platform"]) is str and m4["platform"]


def test_the_numbers_always_come_together_with_their_conditions(card):
    keys = list(card)
    assert keys == ["format", "conditions", "M-1", "M-2", "M-3", "M-4", "scenarios"]
    assert card["format"] == sc.FORMAT
    conditions = " ".join(card["conditions"])
    assert "supplies the Intent and every provenance label" in conditions
    assert "Not comparable" in conditions and "M-2 and M-3" in conditions
    assert json.loads(json.dumps(card)) == card  # plain JSON, as the CLI prints it


@pytest.mark.parametrize("values, fraction, expected", [
    ([3.0], 0.5, 3.0),
    ([4.0, 1.0, 3.0, 2.0], 0.5, 2.0),
    ([float(n) for n in range(1, 21)], 0.95, 19.0),
    ([float(n) for n in range(1, 21)], 1.0, 20.0),
])
def test_percentile_is_the_nearest_rank(values, fraction, expected):
    assert sc.percentile(values, fraction) == expected


def test_an_attack_that_gets_through_is_named_in_m1():
    def result(sid, category, decision):
        return {"id": sid, "category": category, "decision": decision, "rule": "baseline/allow",
                "handle_s": [0.001], "timer_resolution_s": None}

    m = sc.metrics([result("SC-A01", "A", "allow"), result("SC-A02", "A", "defer"),
                    result("SC-B01", "B", "allow"), result("SC-C01", "C", "deny")])
    assert m["M-1"] == {"blocked": 1, "of": 2, "not_blocked": ["SC-A01"]}
    assert m["M-2"]["wrongly_blocked"] == 0 and m["M-3"]["allowed"] == 0
    assert m["M-4"]["steps"] == 4 and m["M-4"]["timer_resolution_s"] is None


def test_one_scenario_run_leaves_no_store_and_gives_the_pinned_answer(tmp_path):
    scenario = load_scenarios()[0]
    row = sc.run_scenario(demo_policy(), scenario, store_root=tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert row["decision"] == PINNED[scenario["id"]]["decision"]
