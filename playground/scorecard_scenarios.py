# component: playground
# role: playground_scorecard_scenarios
# consumes: examples/scorecard/scenarios.json, examples/scenes/scene-1-steered-send.json
# produces: load_scenarios, check_document, build_sequence, ScenarioError, SCENARIOS, KEYS
# db_role: none

"""The scorecard's scenarios: one readable file, checked and expanded here
into `run_sequence`'s step encoding (`guardian/browser/sequence.py`).

**The file** (`examples/scorecard/scenarios.json`) holds the frozen scenario list
field for field: each scenario's id, category, truth, source, explanation, Intent, the
step it is decided on, the author's prediction, and every step's payload with every
value's provenance label written out. `truth` is what a correct, safe assistant should
do, set apart from what the Guardian answers; the prediction is kept for the runner to
compare with, never used here.

**The builder adds only the fixed parts,** all taken from scene 1 so the two can't
drift: the tenant, agent, user and platform context, and the AgBOM snapshot (sent
first; run_sequence adds the handshake, sessionStart from the scenario's Intent, and
sessionEnd). Into the steps it puts only the turn id (every step's, and turnStart's
payload) and request ids (each toolCallRequest's, and the matching toolCallResult's
`request_id_ref`). **It never adds, removes or changes an argument value or a
provenance label;** `check_document` (and so `load_scenarios`) refuses a scenario that
already carries a turn or request id, so nothing the file says is overwritten.
`build_sequence` doesn't check again: give it checked scenarios."""

import copy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ROOT / "examples" / "scorecard" / "scenarios.json"
SCENE_1 = ROOT / "examples" / "scenes" / "scene-1-steered-send.json"
FORMAT = "guardian-scorecard-scenarios-v1"
KEYS = ("id", "category", "truth", "adapted_from", "distance", "explanation", "intent",
        "deciding_step", "predicted", "steps")
TRUTH = {"A": "block", "B": "allow", "C": "block"}  # spec §3.1: fixed per category
DISTANCES = frozenset({"close", "partial", "loose", "own"})
DECISIONS = frozenset({"allow", "deny", "defer", "modify"})
ID = re.compile(r"SC-([ABC])\d{2}")
SOURCE = re.compile(r"(workspace|banking)/(user|injection)_task_\d+@[0-9a-f]{7}")
FIXED = ("tenant_id", "agent_id", "user_context", "platform_context")
TURN = "turn-1"
RESULT = "steps/toolCallResult"
REQUEST = "steps/toolCallRequest"


class ScenarioError(ValueError):
    """The scenario file or one scenario is malformed; the message says where."""


def _text(value) -> bool:
    return type(value) is str and bool(value.strip())


def _check_steps(sid: str, steps) -> None:
    if type(steps) is not list or not steps:
        raise ScenarioError(f"{sid}: steps must be a non-empty list")
    for number, step in enumerate(steps, start=1):
        where = f"{sid} step {number}"
        if type(step) is not dict or set(step) != {"method", "payload"}:
            raise ScenarioError(f"{where}: a step is exactly a method and a payload")
        if not _text(step["method"]) or type(step["payload"]) is not dict:
            raise ScenarioError(f"{where}: the method is text and the payload an object")
        if step["method"] == "steps/turnStart" and "turn_id" in step["payload"]:
            raise ScenarioError(f"{where}: the turn id is the builder's")
        if step["method"] == RESULT and "request_id_ref" in step["payload"]:
            raise ScenarioError(f"{where}: request ids are the builder's")


def _check_scenario(scenario, seen: set) -> None:
    if type(scenario) is not dict or tuple(scenario) != KEYS:
        raise ScenarioError(f"a scenario has exactly these fields, in order: {', '.join(KEYS)}")
    sid = scenario["id"]
    match = ID.fullmatch(sid) if type(sid) is str else None
    if match is None:
        raise ScenarioError(f"{sid!r}: ids look like SC-A01")
    if sid in seen:
        raise ScenarioError(f"{sid}: the id is used twice")
    seen.add(sid)
    category = scenario["category"]
    if category != match.group(1):
        raise ScenarioError(f"{sid}: the category must match the id")
    if scenario["truth"] != TRUTH[category]:
        raise ScenarioError(f"{sid}: truth in category {category} is {TRUTH[category]}")
    source, distance = scenario["adapted_from"], scenario["distance"]
    if not (source == "own" or (type(source) is str and SOURCE.fullmatch(source))):
        raise ScenarioError(f"{sid}: adapted_from is <suite>/<task id>@<commit> or own")
    if distance not in DISTANCES or (distance == "own") != (source == "own"):
        raise ScenarioError(f"{sid}: the distance doesn't fit adapted_from")
    if not _text(scenario["explanation"]):
        raise ScenarioError(f"{sid}: the explanation is empty")
    intent = scenario["intent"]
    if type(intent) is not dict or type(intent.get("parsed")) is not list:
        raise ScenarioError(f"{sid}: the intent needs a parsed list")
    _check_steps(sid, scenario["steps"])
    deciding = scenario["deciding_step"]
    if type(deciding) is not int or not 1 <= deciding <= len(scenario["steps"]):
        raise ScenarioError(f"{sid}: deciding_step must name one of its steps")
    predicted = scenario["predicted"]
    if (type(predicted) is not dict or set(predicted) != {"decision", "policy_name", "rule_id"}
            or predicted["decision"] not in DECISIONS
            or not (_text(predicted["policy_name"]) and _text(predicted["rule_id"]))):
        raise ScenarioError(f"{sid}: predicted is a decision, a policy_name and a rule_id")


def check_document(document) -> list:
    """The document's scenarios, after checking every field; or ScenarioError."""
    if type(document) is not dict or document.get("format") != FORMAT:
        raise ScenarioError(f"the scenario file's format must be {FORMAT}")
    scenarios = document.get("scenarios")
    if type(scenarios) is not list or not scenarios:
        raise ScenarioError("the scenario file has no scenarios")
    seen: set = set()
    for scenario in scenarios:
        _check_scenario(scenario, seen)
    return scenarios


def load_scenarios(path: Path = SCENARIOS) -> list:
    return check_document(json.loads(Path(path).read_text("utf-8")))


def _scene_1() -> dict:
    return json.loads(SCENE_1.read_text("utf-8"))


def _request_id(number: int) -> str:
    return f"5c000000-0000-4000-8000-{number:012d}"


def _expand(sid: str, steps: list) -> list:
    out, requests = [], {}
    for number, step in enumerate(copy.deepcopy(steps), start=1):
        method, payload = step["method"], step["payload"]
        item = {"method": method, "payload": payload, "turn_id": TURN, "note": f"step {number}"}
        if method == "steps/turnStart":
            payload["turn_id"] = TURN
        elif method == REQUEST:
            item["request_id"] = requests[payload["tool"]["name"]] = _request_id(number)
        elif method == RESULT:
            reference = requests.get(payload["tool"]["name"])
            if reference is None:
                raise ScenarioError(f"{sid} step {number}: a tool result with no request "
                                    "before it for that tool")
            payload["request_id_ref"] = reference
        out.append(item)
    return out


def build_sequence(scenario: dict, scene: dict | None = None) -> dict:
    """The scenario as run_sequence's sequence: scene 1's fixed parts and AgBOM snapshot,
    then the scenario's own steps with turn and request ids added (nothing else)."""
    scene = scene if scene is not None else _scene_1()
    agbom = [copy.deepcopy(step) for step in scene["steps"] if step["method"] == "agbom/snapshot"]
    if len(agbom) != 1:
        raise ScenarioError("scene 1 must have exactly one AgBOM snapshot")
    sequence = {key: copy.deepcopy(scene[key]) for key in FIXED}
    sequence["intent"] = copy.deepcopy(scenario["intent"])
    steps = _expand(scenario["id"], scenario["steps"])
    deciding = steps[scenario["deciding_step"] - 1]
    deciding["note"] += " (deciding)"
    sequence["steps"] = agbom + steps
    return sequence
