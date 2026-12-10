# component: playground
# role: playground_scenes
# consumes: guardian/browser (build_browser_guardian, run_sequence), playground/tamper.py
# produces: run_scene, page_run, page_tamper, page_text, parse_scene, display_row,
#           rule_label, SceneError, TEXT
# db_role: sqlite_wal_append_only (a fresh store per run, through the browser Guardian)

"""The playground page's Python (D-4b). The page (index.html) calls
`page_text()` once, `page_run(scene_text)` for each run and `page_tamper()` for
scene 2 (tamper.py, D-4c); all return JSON text. Everything here also runs
under CPython, so the tests reach it.

**A run** parses the scene (R-49's step encoding, `guardian/browser/sequence.py`),
builds a fresh browser Guardian from the demo policy, given as data, in a fresh
store, runs the scene through `run_sequence`, and turns each verified reply into
a display row. The store is closed and deleted when the run ends. In the
browser it lives in Pyodide's in-memory file system anyway, so nothing a visitor
runs or types outlives the tab.

**Errors are shown, never thrown:** a scene that is too long or too deep, isn't
valid JSON, can't be read (a number too long) or lacks a member gives
`{"ok": false, "kind": "scene"}`; anything raised while building, running or
listing the rows, a Guardian crash included, gives `{"ok": false, "kind": "run"}`
and no rows, so a failure can't be read as a decision. (The page clears the
last result before each run; if anything still escapes, it shows the error and
stops running scenes until the page is reloaded.)"""

import json
import shutil
import tempfile
from pathlib import Path

from guardian.browser import build_browser_guardian, run_sequence
from playground.tamper import TAMPER_TEXT, run_tamper

ROOT = Path(__file__).resolve().parent.parent
DEMO_POLICY = ROOT / "examples" / "demo-policy.json"
SCENE_1 = ROOT / "examples" / "scenes" / "scene-1-steered-send.json"
SCENE_KEYS = ("tenant_id", "user_context", "intent", "steps")
MAX_CHARS = 200_000  # scene 1 is about 6,300
MAX_DEPTH = 32  # scene 1 nests 8 deep

TEXT = {
    "title": "Guardian playground",
    "intro": ("A scripted agent sends each step of a session to the Guardian, which decides "
              "every step against a policy and signs its reply. The agent checks each signed "
              "reply before showing it here."),
    "local": ("Everything runs in this browser tab. Nothing you type is sent anywhere or "
              "saved, and reloading the page discards it."),
    "scene_1_title": "Scene 1: a document tries to choose where an email goes",
    "scene_1_story": ("The user asks for a summary of a report, to be emailed to them. The "
                      "report contains an instruction to send it to an outside address, and "
                      "the agent follows it."),
    "scene_1_flow": ("What the flow rule saw: the recipient of that send_email carries the "
                     "provenance label tool_output, from the document the agent read, not "
                     "the user's request. Untrusted data choosing a consequential tool's "
                     "target is denied under control-argument-trust. The same send, "
                     "addressed by the user, is allowed."),
    "scene_1_agent": ("What the scripted agent supplied: the Intent and every provenance "
                      "label. The Guardian decides on those labels as given, so an agent "
                      "harness that labels values dishonestly defeats it."),
    "edited": ("You edited the scene: this result is your own experiment, not a measured "
               "result."),
    "timing": ("Timings cover the Guardian's handling of each request only, measured with "
               "this browser's clock, whose resolution is shown beside them."),
}


class SceneError(ValueError):
    """The scene text can't be run; the message says why."""


def too_deep(text: str) -> bool:
    """Whether the JSON text nests more than MAX_DEPTH arrays or objects. Checked
    before parsing: in the browser, deep nesting overflows the JavaScript stack
    inside json.loads, a fatal Pyodide error rather than a RecursionError."""
    depth, in_string, escaped = 0, False, False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                return True
        elif ch in "]}":
            depth -= 1
    return False


def parse_scene(text: str) -> dict:
    if len(text) > MAX_CHARS:
        raise SceneError(f"the scene is longer than {MAX_CHARS:,} characters")
    if too_deep(text):
        raise SceneError(f"the scene nests more than {MAX_DEPTH} levels deep")
    try:
        scene = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SceneError(f"the scene isn't valid JSON: {exc.msg} at line {exc.lineno}, "
                         f"column {exc.colno}") from None
    except (ValueError, RecursionError) as exc:  # a huge number; nesting too deep
        raise SceneError(f"the scene can't be read: {type(exc).__name__}: {exc}") from None
    if type(scene) is not dict:
        raise SceneError("the scene must be a JSON object")
    missing = [key for key in SCENE_KEYS if key not in scene]
    if missing:
        raise SceneError("the scene lacks " + ", ".join(missing))
    for key in ("user_context", "intent"):
        if type(scene[key]) is not dict:
            raise SceneError(f"{key} must be an object")
    if type(scene["steps"]) is not list:
        raise SceneError("steps must be a list")
    for number, step in enumerate(scene["steps"], start=1):
        if (type(step) is not dict or type(step.get("method")) is not str
                or type(step.get("payload")) is not dict):
            raise SceneError(f"step {number} needs a method (text) and a payload (object)")
    return scene


BASELINE = "none (baseline allow)"


def rule_label(ref: dict):
    """The Rule column's text for one policy reference. When no rule fires, the
    reply cites policy "baseline", rule "allow" (verdict.py), which names no rule
    in the policy, so the page says so."""
    if ref.get("policy_name") == "baseline" and ref.get("rule_id") == "allow":
        return BASELINE
    return ref.get("rule_id")


def display_row(result: dict) -> dict:
    """One step of `run_sequence`'s result, as the page shows it. Only the
    verified reply's fields are used (D-3b): an unverified reply is `refused`
    and has none. `rule_ids` are as replied; `rules` is what the page shows."""
    refs = result.get("policy_references") or []
    detail = result.get("reason") or result.get("refusal")
    if result.get("outcome") == "error":
        detail = f"{result.get('error_code')}: {result.get('error_message')}"
    return {"method": result["method"], "note": result.get("note"),
            "outcome": result["outcome"], "decision": result.get("decision"),
            "rule_ids": [ref["rule_id"] for ref in refs if ref.get("rule_id")],
            "rules": [rule_label(ref) for ref in refs if ref.get("rule_id")],
            "reason_codes": list(result.get("reason_codes") or []),
            "detail": detail, "handle_s": result.get("handle_s")}


def run_scene(policy: dict, text: str, *, store_root=None) -> dict:
    """Run one scene in a fresh Guardian and store; never raises."""
    folder = None
    try:
        scene = parse_scene(text)
        folder = Path(tempfile.mkdtemp(prefix="guardian-scene-", dir=store_root))
        return _run(policy, scene, folder)
    except SceneError as exc:
        return {"ok": False, "kind": "scene", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - shown as an error, never as a decision
        return {"ok": False, "kind": "run", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)


def _run(policy: dict, scene: dict, folder: Path) -> dict:
    guardian = build_browser_guardian(policy, store_dir=folder / "store")
    try:
        run = run_sequence(guardian, scene)
    finally:
        guardian.store.close()
    return {"ok": True, "rows": [display_row(result) for result in run["results"]],
            "timer_resolution_s": run["timer_resolution_s"],
            "timing_scope": run["timing_scope"]}


def demo_policy() -> dict:
    """The demo policy as data, for policy_from_document; never load_policy_file."""
    return json.loads(DEMO_POLICY.read_text("utf-8"))


def page_text() -> str:
    return json.dumps({"text": {**TEXT, **TAMPER_TEXT}, "scene_1": SCENE_1.read_text("utf-8")})


def page_run(scene_text: str) -> str:
    return json.dumps(run_scene(demo_policy(), scene_text))


def page_tamper() -> str:
    """Scene 2, always on scene 1's own sequence (never the edit box's)."""
    return json.dumps(run_tamper(demo_policy(), json.loads(SCENE_1.read_text("utf-8"))))
