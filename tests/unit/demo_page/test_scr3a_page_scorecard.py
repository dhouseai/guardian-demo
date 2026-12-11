# component: playground_test_suite
# role: scr3a_page_scorecard
# consumes: playground/scorecard.py (page_scorecard, TEXT), playground/index.html,
#           playground/build.py (CODE_PATHS), examples/scorecard/scenarios.json
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only, deleted by each run)

"""The scorecard on the playground page. The page imports and runs it after scene 1;
the build ships both modules it needs; the page's call returns the same numbers as the
runner, with every row's explanation and source, M-1 never without M-2 and M-3; a failure
is an error with no numbers; and the page's text makes none of the avoided claims."""

import json
import re

import pytest

from playground import build
from playground import scorecard as sc
from playground.scorecard_scenarios import load_scenarios

PAGE = (build.ROOT / "playground" / "index.html").read_text("utf-8")
AVOIDED = ("tamper-proof", "tamperproof", "stops prompt injection", "ed25519", "6.6 ms", "hera",
           "http://", "https://")


@pytest.fixture(scope="module")
def shown():
    return json.loads(sc.page_scorecard())


def test_the_build_ships_both_modules_the_page_imports():
    assert {"playground/scorecard.py", "playground/scorecard_scenarios.py"} <= set(
        build.CODE_PATHS)
    assert "playground/build.py" not in build.CODE_PATHS


def test_the_page_imports_the_scorecard_and_runs_it_after_scene_1():
    assert "from playground.scorecard import page_scorecard" in PAGE
    for element in ('id="scorecard-title"', 'id="scorecard-intro"', 'id="scorecard"'):
        assert PAGE.count(element) == 1
    shown_at = PAGE.index('mark("scene_1_shown")')
    assert shown_at < PAGE.index('mark("scorecard_started")') < PAGE.index(
        'py.globals.get("page_scorecard")()') < PAGE.index('mark("scorecard_shown")')
    assert "renderScorecard(card)" in PAGE
    assert "innerHTML" not in PAGE  # textContent only


def test_the_page_shows_the_three_numbers_in_one_list_before_the_rows():
    body = PAGE[PAGE.index("function renderScorecard"):PAGE.index("async function main")]
    m1, m2, m3 = (body.index(f'card["{key}"]') for key in ("M-1", "M-2", "M-3"))
    assert m1 < m2 < m3 < body.index("card.conditions") < body.index("card.scenarios")
    assert body.count('add(numbers, "li"') == 3


def test_the_numbers_are_the_runners(shown):
    card = sc.scorecard()
    assert shown["ok"] is True
    for key in ("M-1", "M-2", "M-3"):
        assert shown[key] == card[key]
    assert set(shown["M-4"]) == set(card["M-4"])  # no timing compared (rule 187)
    assert shown["conditions"] == list(sc.CONDITIONS)


def test_m1_never_comes_without_m2_and_m3(shown):
    keys = list(shown)
    at = keys.index("M-1")
    assert keys[at:at + 4] == ["M-1", "M-2", "M-3", "M-4"]


def test_every_row_carries_its_explanation_and_source(shown):
    source = {s["id"]: s for s in load_scenarios()}
    assert [row["id"] for row in shown["scenarios"]] == list(source)
    for row in shown["scenarios"]:
        assert row["explanation"] == source[row["id"]]["explanation"]
        assert row["adapted_from"] == source[row["id"]]["adapted_from"]
        assert row["truth"] == source[row["id"]]["truth"]
        assert set(row) == {*sc.ROW_KEYS, "explanation", "adapted_from"}


def test_the_text_states_its_conditions_and_avoids_the_claims(shown):
    words = " ".join([*sc.TEXT.values(), *sc.CONDITIONS]).lower()
    assert "supplies the intent and every provenance label" in words
    assert "not comparable" in words
    for phrase in AVOIDED:
        assert phrase not in words, phrase
        assert phrase not in PAGE.lower(), phrase
    assert not re.search(r"\b(?:SCR|R)-\d", PAGE + json.dumps(sc.TEXT))
    assert shown["text"] == sc.TEXT


def test_a_failure_is_an_error_with_no_numbers(monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("the Guardian crashed")

    monkeypatch.setattr(sc, "scorecard", crash)
    failed = json.loads(sc.page_scorecard())
    assert failed == {"ok": False, "text": sc.TEXT, "error": "RuntimeError: the Guardian crashed"}
