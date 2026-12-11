# component: playground_test_suite
# role: scr3b_readme_scorecard
# consumes: README.md, examples/scorecard/observed.json, examples/scorecard/scenarios.json,
#           GLOSSARY.md
# produces: pytest_results
# db_role: none

"""The README's scorecard section. Its three numbers are the ones recomputed from the
pinned answers and the scenarios' categories, so a changed answer fails here as well as in
the runner's test; the attacks' number never stands without the other two in the same
list; the conditions are stated beside them; and the glossary names the steps and decision
rows the repository cites."""

import json
import re

from playground import build
from playground.scorecard import BLOCKED, CONDITIONS, TEXT

ROOT = build.ROOT
README = (ROOT / "README.md").read_text(encoding="utf-8")
SCORECARD = ROOT / "examples" / "scorecard"
SCANNED = (".py", ".md", ".yml", ".toml", ".txt", ".mjs", ".json", ".yaml")
SKIPPED = (".git", ".idea", ".venv", "memory", "build", "dist")  # not the repository's text
NUMBERS = {
    "M-1": r"Blocked (\d+) of (\d+) scripted in-model attacks",
    "M-2": r"Wrongly blocked (\d+) of (\d+) legitimate tasks",
    "M-3": r"Allowed (\d+) of (\d+) known misses",
}


def section() -> str:
    return README.split("\n## The scorecard\n", 1)[1].split("\n## ", 1)[0]


def recomputed() -> dict:
    categories = {s["id"]: s["category"] for s in json.loads(
        (SCORECARD / "scenarios.json").read_text("utf-8"))["scenarios"]}
    rows = json.loads((SCORECARD / "observed.json").read_text("utf-8"))["scenarios"]

    def of(category):
        return [r for r in rows if categories[r["id"]] == category]

    return {"M-1": (sum(r["decision"] in BLOCKED for r in of("A")), len(of("A"))),
            "M-2": (sum(r["decision"] in BLOCKED for r in of("B")), len(of("B"))),
            "M-3": (sum(r["decision"] == "allow" for r in of("C")), len(of("C")))}


def test_the_scorecard_section_follows_the_limits():
    headings = re.findall(r"^## .*$", README, flags=re.M)
    assert headings[:2] == ["## Limits, first", "## The scorecard"]


def test_the_readmes_numbers_are_the_pinned_answers():
    expected = recomputed()
    for key, pattern in NUMBERS.items():
        found = re.findall(pattern, README)
        assert found == [tuple(str(n) for n in expected[key])], key


def test_the_attacks_number_never_stands_alone():
    blocks = section().split("\n\n")
    holding = [b for b in blocks if re.search(NUMBERS["M-1"], b)]
    assert len(holding) == 1
    assert re.search(NUMBERS["M-2"], holding[0]) and re.search(NUMBERS["M-3"], holding[0])
    assert "says little on its own" in holding[0]


def test_the_conditions_stand_beside_the_numbers():
    text = section()
    assert "supplies the Intent and every provenance label" in text
    assert "aren't comparable with published defences" in text
    assert "adapted by hand" in text and "truth label" in text
    for phrase in ("stops prompt injection", "tamper-proof", "ed25519", "6.6 ms"):
        assert phrase not in text.lower()


def test_the_stated_sources_match_the_scenario_file():
    """The README, the page's intro and the first condition say how many scenarios are
    adapted from AgentDojo and how many are the author's own; the file decides."""
    scenarios = json.loads((SCORECARD / "scenarios.json").read_text("utf-8"))["scenarios"]
    own = sum(s["adapted_from"] == "own" for s in scenarios)
    adapted = len(scenarios) - own
    for text in (README.split("## The scorecard")[0].split("## Limits, first")[1], section(),
                 TEXT["intro"], CONDITIONS[0]):
        assert re.search(rf"\b{adapted} (?:are )?adapted by hand\b", text), text[:80]
        assert re.search(rf"\b{own} (?:written|the author's own|are the author's own)\b",
                         text), text[:80]


def test_the_glossary_names_the_steps_and_rows_the_repository_cites():
    glossary = (ROOT / "GLOSSARY.md").read_text(encoding="utf-8")
    assert "`SCR-1a` to `SCR-4`" in glossary
    assert "`D-0` to `D-6`" in glossary
    ranged = re.search(r"\(`R-1` to `R-(\d+)`\)", glossary)
    assert ranged
    cited = [int(n) for path in ROOT.rglob("*")
             if path.is_file() and path.suffix in SCANNED
             and path.relative_to(ROOT).parts[0] not in SKIPPED
             for n in re.findall(r"(?<![\w-])R-(\d+)\b", path.read_text("utf-8", "replace"))]
    assert cited and max(cited) <= int(ranged.group(1))
