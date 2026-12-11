# component: playground_test_suite
# role: d5c_test_readme
# consumes: README.md, docs/scene-1.png, playground/build.py
# produces: pytest_results
# db_role: none

"""D-5c (R-75, R-76): the README exists and puts its limits first, HMAC before
anything else; it makes none of the claims the repository avoids; every repository
path it names exists, and its screenshot is a small PNG. The clean-machine run that
follows it literally is in the D-5c report."""

import re

from playground import build

ROOT = build.ROOT
README = ROOT / "README.md"
# Files the README names that are in the built site, not the repository.
SITE_FILES = {"THIRD_PARTY_NOTICES.txt", "code.zip"}
PATH_IN_TEXT = re.compile(
    r"(?<![\w./-])(?:guardian|playground|tools|tests|examples|specification|docs)/[\w./-]*"
    r"|(?<![\w./-])requirements-[a-z]+\.txt")
FILE_NAME = re.compile(r"[\w.-]+\.(?:md|toml|txt|json|py|mjs|yml|png|zip)|LICENSE|NOTICE")


def readme() -> str:
    return README.read_text(encoding="utf-8")


def named_paths(text: str) -> set:
    """Every repository path the README names: in inline code, in link targets and
    in its command blocks. Paths outside the clone (`../`) and venv paths aren't."""
    names = {m.group(0).rstrip(".") for m in PATH_IN_TEXT.finditer(text)}
    for token in re.findall(r"`([^`\n]+)`", text):
        if " " in token or token.startswith(("../", "..\\", ".venv", "http")):
            continue
        if "/" in token or FILE_NAME.fullmatch(token):
            names.add(token)
    names.update(t for t in re.findall(r"\]\(([^)\s]+)\)", text) if "://" not in t)
    return names


def test_the_readme_puts_its_limits_first_hmac_first():
    text = readme()
    headings = re.findall(r"^## .*$", text, flags=re.M)
    assert headings[0] == "## Limits, first"
    limits = text.split("## Limits, first", 1)[1].split("\n## ", 1)[0]
    first = limits.strip().split("\n- ")[0]
    assert "HMAC" in first
    assert "public-key" in first and "forge" in first and "offline" in first
    assert "isn't chained" in limits  # rule 112
    assert "provenance label" in limits and "third-party agents" in limits
    assert "scorecard is the author's own test" in limits  # the scorecard is in now


def test_the_readme_makes_none_of_the_avoided_claims():
    text = readme().lower()
    for phrase in ("tamper-proof", "tamperproof", "stops prompt injection", "ed25519",
                   "p99", "6.6 ms", "protects the stored decision"):
        assert phrase not in text, phrase
    for line in text.splitlines():
        if "signed" in line and "record" in line:
            assert "hmac" in line, line


def test_every_repository_path_the_readme_names_exists():
    names = named_paths(readme())
    assert {"docs/scene-1.png", "playground/serve_local.py", "tools/pyodide/run.mjs",
            "requirements-dev.txt", "GLOSSARY.md"} <= names  # the scan finds them
    missing = sorted(n for n in names - SITE_FILES if not (ROOT / n).exists())
    assert not missing
    source = (ROOT / "playground" / "build.py").read_text(encoding="utf-8")
    for name in SITE_FILES:
        assert name in source  # the build writes it into the site


def test_the_screenshot_is_a_small_png():
    data = (ROOT / "docs" / "scene-1.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) < 300_000
