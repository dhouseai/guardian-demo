# component: playground_test_suite
# role: d4c_playground_scene_2_tamper
# consumes: playground/tamper.py, playground/scenes.py, playground/index.html,
#           guardian/acs_guardian (store), specification/acs/v0.1.0/context-entry.json
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only, deleted by each run)

"""D-4c: scene 2. On copies of scene 1's closed store, an edit to what a step
asked for is reported as a break by the verification `verify-chain` runs; an
edit to the stored decision passes, which is this Guardian's documented limit
(D-3c report §7), pinned here on purpose. The close-then-copy step loses no
entry, the edit never writes through ChainStore, and the page's text says the
decision isn't chained and claims nothing it doesn't show (rule 112, C-05)."""

import json

import pytest

from guardian.acs_guardian.store import ChainStore
from playground import build, scenes, tamper

SCENE = json.loads(scenes.SCENE_1.read_text("utf-8"))
TENANT_FILE = "tenant-74656e616e742d643362.sqlite3"


def _run(tmp_path, scene=SCENE):
    result = tamper.run_tamper(scenes.demo_policy(), scene, store_root=tmp_path)
    assert list(tmp_path.iterdir()) == []  # the store and its copies are deleted
    return result


@pytest.fixture
def cases(tmp_path):
    result = _run(tmp_path)
    assert result["ok"], result
    assert [c["case"] for c in result["cases"]] == list(tamper.CASES)
    return {c["case"]: c for c in result["cases"]}


def test_the_store_is_closed_before_it_is_copied(tmp_path):
    # closing the last connection checkpoints the WAL: no -wal or -shm is copied
    assert _run(tmp_path)["copied_files"] == ["store-layout", TENANT_FILE]


def test_an_unedited_copy_verifies_with_every_entry_of_the_live_session(monkeypatch, tmp_path):
    published = []
    real = tamper.run_sequence

    def counting(guardian, scene):
        run = real(guardian, scene)
        published.extend(r["chain_hash"] for r in run["results"] if r.get("chain_hash"))
        return run

    monkeypatch.setattr(tamper, "run_sequence", counting)
    unedited = {c["case"]: c for c in _run(tmp_path)["cases"]}["unedited"]
    assert len(published) == 9  # every step but the handshake appended an entry
    assert unedited["change"] is None
    assert unedited["check"] == {"ok": True, "reason": None, "entries": len(published),
                                 "heads": {"ok": True, "checked": len(published)}}


def test_an_edit_to_what_was_asked_breaks_the_chain(cases):
    change, check = cases["request"]["change"], cases["request"]["check"]
    assert (change["row"], change["method"]) == (8, "steps/toolCallRequest")  # the denied send
    assert change["column"] == "request_hash, inside the entry"
    assert change["old"] != change["new"] and len(change["old"]) == len(change["new"])
    assert check["ok"] is False and check["reason"] == "chain.entry_hash_mismatch"
    assert "heads" not in check


def test_an_edit_to_the_stored_decision_passes_the_documented_limit(cases, tmp_path):
    """This Guardian doesn't chain the decision: it is kept only in the store's
    decision column, and ACS v0.1's ContextEntry defines no member for it. So
    this edit passes both checks. A change that chains the decision makes this
    test fail on purpose (the denied step's chained entry then carries it): then
    update scene 2's text and this test together."""
    change, check = cases["decision"]["change"], cases["decision"]["check"]
    assert (change["row"], change["column"]) == (8, "the decision column beside the entry")
    assert (change["old"], change["new"]) == ("deny", "allow")
    assert check == {"ok": True, "reason": None, "entries": 9,
                     "heads": {"ok": True, "checked": 9}}
    schema = json.loads((build.ROOT / "specification" / "acs" / "v0.1.0" /
                         "context-entry.json").read_text("utf-8"))
    assert not [name for name in schema["properties"] if "decision" in name.lower()]
    # the tripwire: what the chain covers is the entry, so read the denied step's entry
    guardian = tamper.build_browser_guardian(scenes.demo_policy(), store_dir=tmp_path / "store")
    try:
        run = tamper.run_sequence(guardian, SCENE)
        entries = guardian.store.entries(SCENE["tenant_id"], run["session_id"])
    finally:
        guardian.store.close()
    denied = [r["chain_hash"] for r in run["results"] if r.get("decision") == "deny"]
    entry = next(e for e in entries if e["entry_hash"] == denied[0])
    assert "decision" not in entry and set(entry) <= set(schema["properties"])


def test_the_edits_never_write_through_the_chain_store(monkeypatch, tmp_path):
    real = tamper.run_sequence

    def then_lock(guardian, scene):
        run = real(guardian, scene)

        def refuse(*args, **kwargs):
            raise AssertionError("scene 2 wrote through ChainStore")

        for name in ("open_session", "append", "close_session", "terminate_open_sessions"):
            monkeypatch.setattr(ChainStore, name, refuse)
        return run

    monkeypatch.setattr(tamper, "run_sequence", then_lock)
    result = _run(tmp_path)
    assert result["ok"], result
    assert [c["check"]["ok"] for c in result["cases"]] == [True, False, True]


def test_a_session_with_no_denial_is_an_error_not_a_result(tmp_path):
    steps = [step for step in SCENE["steps"] if step.get("note") != "steered"]
    result = _run(tmp_path, {**SCENE, "steps": steps})
    assert result == {"ok": False, "kind": "run",
                      "error": "ValueError: the session has no denied step to edit"}


def test_the_pages_entry_point_returns_json():
    shown = json.loads(scenes.page_tamper())
    assert shown["ok"] and [c["check"]["ok"] for c in shown["cases"]] == [True, False, True]


def test_scene_2s_text_says_the_decision_isnt_chained_and_claims_nothing_more():
    sentences = " ".join(tamper.TAMPER_TEXT.values()).lower()
    for phrase in ("tamper-proof", "tamper proof", "stops prompt injection", "hera",
                   "protect", "guarantee"):
        assert phrase not in sentences
    assert "the verify-chain command runs" in tamper.TAMPER_TEXT["scene_2_story"]
    decision = tamper.TAMPER_TEXT["scene_2_decision_says"]
    assert "is not caught" in decision and "doesn't put the decision in the chained" in decision
    assert decision.endswith("only to someone who holds their HMAC key.")
    chain = tamper.TAMPER_TEXT["scene_2_chain"]
    assert "HMAC" in chain and "not to an outsider" in chain  # R-7: where the chain is shown


def test_the_page_runs_scene_2_only_from_its_button():
    page = (build.ROOT / "playground" / "index.html").read_text("utf-8")
    assert '<button id="tamper" type="button" disabled' in page
    assert page.count("pageTamper()") == 1 and "$(\"tamper\").onclick" in page
    assert "r.rules.join" in page  # D-4c: the Rule column's label
