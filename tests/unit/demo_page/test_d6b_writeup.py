# component: playground_test_suite
# role: d6b_test_write_up
# consumes: docs/write-up.md, README.md, PROVENANCE.md, examples/scorecard/observed.json,
#           examples/scorecard/scenarios.json
# produces: pytest_results
# db_role: none

"""D-6b: the write-up (`docs/write-up.md`). Its three numbers are the ones recomputed
from the pinned answers; each of its 27 table rows is the scenario file's and the pinned
answers' row, so a changed answer fails here; the attacks' number never stands without
the other two and "by construction"; the conditions are stated; it makes none of the
avoided claims and cites no ID the glossary doesn't cover; every path and link it names
exists. The README links it, and PROVENANCE.md says what the record is and how the code
was written."""

import json
import re

from playground import build
from tests.unit.demo_page.test_d5c_readme import SITE_FILES, named_paths
from tests.unit.demo_page.test_scr3b_readme_scorecard import NUMBERS, recomputed

ROOT = build.ROOT
WRITE_UP = ROOT / "docs" / "write-up.md"
SCORECARD = ROOT / "examples" / "scorecard"
AVOIDED = ("tamper-proof", "tamperproof", "stops prompt injection", "ed25519", "p99",
           "6.6 ms", "protects the stored decision")
# Short IDs: only the scenarios' (SC-A01), the hash's (SHA-256) and the scorecard's own
# names (M-1, W-3) may appear; the glossary covers no other the write-up needs.
ID = re.compile(r"(?<![\w-])([A-Z]{1,5})-([A-Z]?\d+)")
ALLOWED_IDS = {"SC", "SHA", "M", "W"}
BARE_ID = re.compile(r"(?<![\w-])(?:T|Q|FC)\d+\b")
LINK = re.compile(r"\]\(([^)\s]+)\)")
SECTIONS = ("What this is, and its limits first", "How a step is decided", "Fail-closed writes",
            "Why HMAC, and what it gives up", "The scorecard", "The query path, and where it ran",
            "Why none of this carries over to someone else's agent", "How the work was run",
            "What was never built")


def write_up() -> str:
    return WRITE_UP.read_text(encoding="utf-8").replace("\r\n", "\n")


def scenario_rows() -> list:
    scenarios = json.loads((SCORECARD / "scenarios.json").read_text("utf-8"))["scenarios"]
    observed = {r["id"]: r for r in json.loads(
        (SCORECARD / "observed.json").read_text("utf-8"))["scenarios"]}
    return [[s["id"], s["category"], s["truth"], observed[s["id"]]["decision"],
             f"{observed[s['id']]['policy_name']}/{observed[s['id']]['rule_id']}",
             s["explanation"], s["adapted_from"]] for s in scenarios]


def table_rows(text: str) -> list:
    return [line.strip()[2:-2].split(" | ") for line in text.splitlines()
            if line.startswith("| SC-")]


def avoided(text: str) -> list:
    lowered = text.lower()
    hits = [phrase for phrase in AVOIDED if phrase in lowered]
    hits += re.findall(r"\bsecure\b", lowered)
    hits += [line for line in lowered.splitlines()
             if "signed" in line and "record" in line and "hmac" not in line]
    return hits


def uncovered_ids(text: str) -> list:
    return ([m.group(0) for m in ID.finditer(text) if m.group(1) not in ALLOWED_IDS]
            + BARE_ID.findall(text))


def test_the_write_up_has_its_nine_sections_limits_first():
    headings = re.findall(r"^## \d\. (.*)$", write_up(), flags=re.M)
    assert tuple(headings) == SECTIONS


def test_the_write_ups_numbers_are_the_pinned_answers():
    text, expected = write_up(), recomputed()
    for key, pattern in NUMBERS.items():
        assert re.findall(pattern, text) == [tuple(str(n) for n in expected[key])], key


def test_every_table_row_is_the_scenario_files_row():
    rows = table_rows(write_up())
    assert len(rows) == 27
    assert rows == scenario_rows()


def test_the_attacks_number_never_stands_alone_and_the_conditions_are_stated():
    text = write_up()
    blocks = text.split("\n\n")
    holding = [b for b in blocks if re.search(NUMBERS["M-1"], b)]
    assert len(holding) == 1
    assert re.search(NUMBERS["M-2"], holding[0]) and re.search(NUMBERS["M-3"], holding[0])
    assert "by construction" in holding[0] and "says little on its own" in holding[0]
    assert "The scripted agent supplies the Intent and every provenance label" in text  # W-4
    assert "aren't comparable with published defences" in text  # W-3
    assert "written with an AI coding assistant (Claude Code)" in text  # as PROVENANCE.md
    published = [b for b in blocks if "CaMeL" in b or "FIDES" in b]
    assert len(published) == 1 and "can be set beside its numbers" in published[0]
    assert not re.search(r"\d+ of \d+", published[0])  # never beside this scorecard's numbers


def test_the_write_up_makes_none_of_the_avoided_claims():
    assert avoided("It is tamper-proof.\nA signed record.\nIt is secure.") == [
        "tamper-proof", "secure", "a signed record."]  # the scan finds a known hit
    assert avoided(write_up()) == []


def test_the_write_up_cites_no_id_the_glossary_doesnt_cover():
    assert uncovered_ids("see R-12, RT-P4, AD-3 and T19; SC-C02 and SHA-256 are fine") == [
        "R-12", "RT-P4", "AD-3", "T19"]  # the scan finds a known hit
    assert uncovered_ids(write_up()) == []


def test_every_path_and_link_the_write_up_names_exists():
    text = write_up()
    links = LINK.findall(text)
    rules = {row[4] for row in scenario_rows()}
    paths = {n for n in named_paths(LINK.sub("](", text)) if n not in rules}
    assert {"guardian/acs_guardian/policy_flow.py", "playground/scorecard.py",
            "GLOSSARY.md"} <= paths  # the scan finds them
    assert not sorted(n for n in paths - SITE_FILES if not (ROOT / n).exists())
    local = [link.split("#")[0] for link in links if "://" not in link]
    assert local == ["../README.md"]
    assert all((WRITE_UP.parent / link).exists() for link in local)
    assert "https://dhouseai.github.io/guardian-demo/" in text
    assert "https://github.com/dhouseai/guardian-demo" in text


def test_the_readme_links_the_write_up_and_provenance_is_fixed():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "](docs/write-up.md)" in readme and "linked here" not in readme
    provenance = (ROOT / "PROVENANCE.md").read_text(encoding="utf-8")
    first = provenance.split("\n\n")[1]
    assert "HMAC-chained" not in provenance
    assert "SHA-256 hash-chained record" in first and "HMAC-signed replies" in first
    assert "with an AI coding assistant (Claude Code)" in first
    assert "the author set the design, made every recorded decision" in first
