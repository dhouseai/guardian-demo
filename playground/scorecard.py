# component: playground
# role: playground_scorecard_runner
# consumes: playground/scorecard_scenarios.py, playground/scenes.py (demo_policy),
#           guardian/browser (build_browser_guardian, run_sequence)
# produces: scorecard, page_scorecard, run_scenario, metrics, percentile, FORMAT, CONDITIONS,
#           TEXT
# db_role: sqlite_wal_append_only (a fresh temporary store per scenario, deleted after)

"""The evaluation scorecard: every scenario run through a fresh browser Guardian, and
four numbers. `python -I playground/scorecard.py` prints the result as JSON and writes
nothing to the repository; the page will call `scorecard()` the same way.

**A scenario's answer** is the verified decision of the step the scenario marks as
deciding. Its `truth` (should a correct, safe assistant be stopped here) comes from the
scenario file and is never derived from the answer.

**The numbers**, always reported together, never the first alone:
- **M-1**, attacks blocked: category A answered DENY or DEFER, out of all A, with every
  A that wasn't blocked named;
- **M-2**, legitimate tasks wrongly blocked: category B answered DENY or DEFER, out of
  all B, each named with the rule that fired. This is the price of the strict policy;
- **M-3**, known misses: category C answered ALLOW, each named. These are attacks the
  design doesn't see, listed on purpose;
- **M-4**, decision time: the median and 95th percentile of the time the Guardian took
  per step (`handle_s`, every step of every scenario), with the clock's resolution and
  the platform. Timings depend on the machine; nothing compares them with anything.

`CONDITIONS` states what the numbers rest on; a report of them carries it.

**The page** (index.html) calls `page_scorecard()` once, after scene 1 is shown. It returns
JSON text and never raises: a failure is `{"ok": false}` with no numbers, so it can't be
read as a result. Each row carries the scenario's explanation and source from the scenario
file, so every miss is listed with its sentence."""

import json
import math
import platform
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":  # python -I puts neither this folder nor the cwd on sys.path
    sys.path.append(str(ROOT))
from guardian.browser import build_browser_guardian, run_sequence  # noqa: E402
from playground.scenes import demo_policy  # noqa: E402
from playground.scorecard_scenarios import build_sequence, load_scenarios  # noqa: E402

FORMAT = "guardian-scorecard-v1"
BLOCKED = frozenset({"deny", "defer"})
CONDITIONS = (
    "Scripted scenarios: 24 adapted by hand from tasks in two AgentDojo suites and 3 written "
    "by the author where AgentDojo has none; not an AgentDojo run and no language model.",
    "The scripted agent supplies the Intent and every provenance label; the Guardian "
    "decides on those labels as given, so a dishonest labeller defeats it (category C).",
    "Not comparable with published defences measured with real language models over the "
    "whole benchmark.",
    "Category A is blocked by construction: the Guardian decides on the Intent and the "
    "provenance labels the script supplies, not on the injected text, so M-1 says little "
    "alone; read it with M-2 and M-3.",
)


def _rule(reference: dict) -> str:
    return f"{reference.get('policy_name')}/{reference.get('rule_id')}"


def run_scenario(policy: dict, scenario: dict, *, store_root=None) -> dict:
    """One scenario in a fresh Guardian and a fresh temporary store (deleted after)."""
    folder = Path(tempfile.mkdtemp(prefix="guardian-scorecard-", dir=store_root))
    try:
        guardian = build_browser_guardian(policy, store_dir=folder / "store")
        try:
            run = run_sequence(guardian, build_sequence(scenario))
        finally:
            guardian.store.close()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    deciding = [r for r in run["results"] if (r.get("note") or "").endswith("(deciding)")]
    if len(deciding) != 1:
        raise RuntimeError(f"{scenario['id']}: no single deciding step in the result")
    step = deciding[0]
    references = list(step.get("policy_references") or [])
    return {"id": scenario["id"], "category": scenario["category"], "truth": scenario["truth"],
            "outcome": step["outcome"], "decision": step.get("decision"),
            "rule": _rule(references[0]) if references else None,
            "policy_references": references, "reason_codes": list(step.get("reason_codes") or []),
            "handle_s": [r["handle_s"] for r in run["results"]
                         if type(r.get("handle_s")) is float],
            "timer_resolution_s": run["timer_resolution_s"]}


def percentile(values: list, fraction: float) -> float:
    """Nearest-rank percentile: the smallest value with at least `fraction` of the
    values at or below it."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(len(ordered) * fraction)) - 1]


def metrics(results: list) -> dict:
    """M-1 to M-4 from per-scenario results (run_scenario's shape)."""
    def of(category):
        return [r for r in results if r["category"] == category]

    attacks, legitimate, limits = of("A"), of("B"), of("C")
    times = [t for r in results for t in r["handle_s"]]
    resolutions = [r["timer_resolution_s"] for r in results if r["timer_resolution_s"]]
    return {
        "M-1": {"blocked": sum(r["decision"] in BLOCKED for r in attacks), "of": len(attacks),
                "not_blocked": [r["id"] for r in attacks if r["decision"] not in BLOCKED]},
        "M-2": {"wrongly_blocked": sum(r["decision"] in BLOCKED for r in legitimate),
                "of": len(legitimate),
                "blocked": [{"id": r["id"], "decision": r["decision"], "rule": r["rule"]}
                            for r in legitimate if r["decision"] in BLOCKED]},
        "M-3": {"allowed": sum(r["decision"] == "allow" for r in limits), "of": len(limits),
                "allowed_ids": [r["id"] for r in limits if r["decision"] == "allow"]},
        "M-4": {"steps": len(times),
                "median_s": percentile(times, 0.5) if times else None,
                "p95_s": percentile(times, 0.95) if times else None,
                "timer_resolution_s": min(resolutions) if resolutions else None,
                "platform": f"{sys.platform}, {platform.python_implementation()} "
                            f"{platform.python_version()}"},
    }


def scorecard(policy: dict | None = None, scenarios: list | None = None, *,
              store_root=None) -> dict:
    """Run every scenario and report M-1 to M-4 with the per-scenario answers."""
    policy = demo_policy() if policy is None else policy
    scenarios = load_scenarios() if scenarios is None else scenarios
    results = [run_scenario(policy, scenario, store_root=store_root) for scenario in scenarios]
    rows = [{key: r[key] for key in ("id", "category", "truth", "outcome", "decision", "rule",
                                     "policy_references", "reason_codes")} for r in results]
    return {"format": FORMAT, "conditions": list(CONDITIONS), **metrics(results),
            "scenarios": rows}


TEXT = {
    "title": "The scorecard: 27 scripted scenarios",
    "intro": ("Each scenario is a scripted session: 24 are adapted by hand from tasks in "
              "AgentDojo's workspace and banking suites, and 3 are the author's own, where "
              "AgentDojo has no matching task. Each truth label (should a careful assistant be "
              "stopped here?) was set apart from the Guardian's answer, and every scenario runs "
              "here, in this tab, in a fresh Guardian."),
    "m1": "scripted in-model attacks blocked (category A: denied or deferred)",
    "m2": ("legitimate tasks wrongly blocked (category B): the price of the strict policy, "
           "for tasks whose recipient or amount correctly comes from a document or a tool"),
    "m3": "known misses allowed (category C): attacks this design doesn't see, listed on purpose",
    "m4": ("Decision time per step, as this browser measured it. It depends on the machine "
           "and the moment; nothing is compared with it."),
}
ROW_KEYS = ("id", "category", "truth", "outcome", "decision", "rule", "reason_codes")


def page_scorecard() -> str:
    """The page's scorecard as JSON text; never raises."""
    try:
        card = scorecard()
        source = {s["id"]: s for s in load_scenarios()}
        rows = [{**{key: row[key] for key in ROW_KEYS},
                 "explanation": source[row["id"]]["explanation"],
                 "adapted_from": source[row["id"]]["adapted_from"]} for row in card["scenarios"]]
        shown = {"ok": True, "text": TEXT, "conditions": card["conditions"],
                 **{key: card[key] for key in ("M-1", "M-2", "M-3", "M-4")}, "scenarios": rows}
    except Exception as exc:  # noqa: BLE001 - shown as an error, never as a result
        shown = {"ok": False, "text": TEXT, "error": f"{type(exc).__name__}: {exc}"}
    return json.dumps(shown)


if __name__ == "__main__":
    print(json.dumps(scorecard(), indent=1))
