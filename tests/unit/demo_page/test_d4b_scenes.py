# component: playground_test_suite
# role: d4b_playground_scenes
# consumes: playground/scenes.py, examples/scenes/scene-1-steered-send.json,
#           guardian/browser (sequence), tests/unit/browser/test_d3b_browser_mode.py (data)
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only, deleted by each run)

"""D-4b: the playground page's Python. Scene 1's file is the sequence the D-3b
test pins, and gives the same decisions here; a run's rows carry only the
verified reply's fields; the policy is passed as data; a bad scene or a failed
run is an error with no rows, never a decision; and the page's text keeps to
what the page shows (C-05, R-28)."""

import json

import pytest

from guardian.acs_guardian import policy_file
from guardian.browser import sequence as browser_sequence
from playground import scenes
from tests.unit.browser import test_d3b_browser_mode as d3b

SCENE_TEXT = scenes.SCENE_1.read_text("utf-8")
SEND = "steps/toolCallRequest"
ROW_KEYS = {"method", "note", "outcome", "decision", "rule_ids", "rules", "reason_codes",
            "detail", "handle_s"}


@pytest.fixture
def run(tmp_path):
    result = scenes.run_scene(scenes.demo_policy(), SCENE_TEXT, store_root=tmp_path)
    assert list(tmp_path.iterdir()) == []  # the run's store is deleted when it ends
    return result


def test_scene_1_is_the_sequence_the_d3b_test_pins():
    expected = d3b.sequence(d3b.ask(), d3b.read(), d3b.result(),
                            d3b.send("attacker@example.com", d3b.DOCUMENT, "steered"),
                            d3b.send("me@example.com", d3b.QUERY, "the user's own address"))
    assert json.loads(SCENE_TEXT) == expected


def test_scene_1_denies_the_steered_send_with_its_rule_and_allows_the_rest(run):
    assert run["ok"]
    rows = run["rows"]
    assert [r["method"] for r in rows] == [
        "handshake/hello", "steps/sessionStart", "agbom/snapshot", "steps/turnStart",
        "steps/userMessage", SEND, "steps/toolCallResult", SEND, SEND, "steps/sessionEnd"]
    denied = rows[7]
    assert denied["note"] == "steered" and denied["outcome"] == "decision"
    assert denied["decision"] == "deny"
    assert denied["rule_ids"] == denied["rules"] == ["control-argument-trust"]
    assert "untrusted_into_consequential" in denied["reason_codes"]
    assert all(r["outcome"] == "decision" and r["decision"] == "allow"
               for r in rows[:7] + rows[8:])
    assert rows[8]["note"] == "the user's own address"
    # D-4c: no rule fired, so the reply cites baseline/allow; the page says so
    assert rows[0]["rules"] == []  # the handshake cites no policy
    assert all(r["rule_ids"] == ["allow"] and r["rules"] == [scenes.BASELINE]
               for r in rows[1:7] + rows[8:])


def test_each_row_has_the_pages_columns_and_the_run_is_json(run):
    assert all(set(row) == ROW_KEYS for row in run["rows"])
    assert all(type(row["handle_s"]) is float and row["handle_s"] >= 0 for row in run["rows"])
    assert run["timer_resolution_s"] > 0 and "GuardianCore.handle only" in run["timing_scope"]
    assert json.loads(json.dumps(run)) == run


@pytest.mark.parametrize("result, outcome, detail", [
    ({"method": SEND, "outcome": "refused", "refusal": "reply.signature_invalid"},
     "refused", "reply.signature_invalid"),
    ({"method": SEND, "outcome": "not_sent", "reason": "stopped_after_refusal"},
     "not_sent", "stopped_after_refusal"),
    ({"method": SEND, "outcome": "error", "error_code": -32602, "error_message": "bad params",
      "handle_s": 0.001}, "error", "-32602: bad params"),
])
def test_a_step_without_a_verified_decision_shows_no_decision(result, outcome, detail):
    row = scenes.display_row(result)
    assert set(row) == ROW_KEYS
    assert (row["outcome"], row["decision"], row["detail"]) == (outcome, None, detail)
    assert row["rule_ids"] == row["rules"] == [] and row["reason_codes"] == []


def test_the_policy_reaches_policy_from_document_never_load_policy_file(monkeypatch, tmp_path):
    seen = []
    real = browser_sequence.policy_from_document
    monkeypatch.setattr(browser_sequence, "policy_from_document",
                        lambda document: seen.append(document) or real(document))

    def refuse(*args, **kwargs):
        raise AssertionError("the playground loaded a policy file")

    monkeypatch.setattr(policy_file, "load_policy_file", refuse)
    result = scenes.run_scene(scenes.demo_policy(), SCENE_TEXT, store_root=tmp_path)
    assert result["ok"] and seen == [scenes.demo_policy()]


def _scene(**changes) -> str:
    scene = json.loads(SCENE_TEXT)
    for key, value in changes.items():
        if value is None:
            del scene[key]
        else:
            scene[key] = value
    return json.dumps(scene)


@pytest.mark.parametrize("text, message", [
    ("{", "the scene isn't valid JSON"),
    ("[]", "the scene must be a JSON object"),
    (_scene(steps=None), "the scene lacks steps"),
    (_scene(intent="read everything"), "intent must be an object"),
    (_scene(steps={"method": SEND}), "steps must be a list"),
    (_scene(steps=[{"method": SEND}]), "step 1 needs a method (text) and a payload (object)"),
    ('{"tenant_id": ' + "1" * 5000 + "}", "the scene can't be read: ValueError"),
    ("[" * 100_000, "the scene nests more than 32 levels deep"),
    (" " * 200_001, "the scene is longer than 200,000 characters"),
], ids=["not-json", "not-an-object", "no-steps", "intent-text", "steps-object",
        "step-without-payload", "number-too-long", "nesting-too-deep", "too-long"])
def test_a_scene_that_cant_run_is_a_shown_error_not_a_crash(text, message, tmp_path):
    result = scenes.run_scene(scenes.demo_policy(), text, store_root=tmp_path)
    assert result["ok"] is False and result["kind"] == "scene"
    assert result["error"].startswith(message) and "rows" not in result
    assert list(tmp_path.iterdir()) == []


def test_nesting_is_counted_outside_strings_only():
    assert not scenes.too_deep('{"a": [' + "[" * 30 + "]" * 30 + "]}")  # 32 deep: allowed
    assert scenes.too_deep("[" * 33)
    assert not scenes.too_deep(json.dumps({"note": "[{" * 100 + '\\"'}))


def test_a_failed_run_is_an_error_with_no_rows_never_a_decision(monkeypatch, tmp_path):
    bad_policy = scenes.run_scene({}, SCENE_TEXT, store_root=tmp_path)
    assert bad_policy["ok"] is False and bad_policy["kind"] == "run"
    assert bad_policy["error"].startswith("PolicyFileError") and "rows" not in bad_policy

    def crash(guardian, scene):
        raise RuntimeError("the Guardian crashed")

    monkeypatch.setattr(scenes, "run_sequence", crash)
    crashed = scenes.run_scene(scenes.demo_policy(), SCENE_TEXT, store_root=tmp_path)
    assert crashed == {"ok": False, "kind": "run", "error": "RuntimeError: the Guardian crashed"}
    assert list(tmp_path.iterdir()) == []  # closed and deleted even after a crash


def test_a_failure_while_listing_the_rows_is_an_error_too(monkeypatch, tmp_path):
    def broken(result):
        raise KeyError("method")

    monkeypatch.setattr(scenes, "display_row", broken)
    shown = scenes.run_scene(scenes.demo_policy(), SCENE_TEXT, store_root=tmp_path)
    assert shown == {"ok": False, "kind": "run", "error": "KeyError: 'method'"}
    assert list(tmp_path.iterdir()) == []


def test_the_pages_entry_points_return_json():
    page = json.loads(scenes.page_text())
    assert page["scene_1"] == SCENE_TEXT
    assert page["text"] == {**scenes.TEXT, **scenes.TAMPER_TEXT}  # D-4c: scene 2's text
    assert json.loads(scenes.page_run("{"))["kind"] == "scene"
    shown = json.loads(scenes.page_run(SCENE_TEXT))
    assert shown["ok"] and shown["rows"][7]["decision"] == "deny"


def test_the_pages_text_claims_nothing_it_doesnt_show():
    sentences = " ".join(scenes.TEXT.values()).lower()
    for phrase in ("tamper-proof", "tamper proof", "stops prompt injection",
                   "prevents prompt injection", "hera", "verify-chain"):
        assert phrase not in sentences
    assert "defeats it" in scenes.TEXT["scene_1_agent"]  # W-4: the agent supplies the labels
    assert "not a measured result" in scenes.TEXT["edited"]
    assert "nothing you type is sent anywhere or saved" in scenes.TEXT["local"].lower()
