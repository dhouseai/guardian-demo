"""Unit tests for guardian.shared.wiki_writer."""

import inspect

from guardian.shared import wiki_writer
from guardian.shared.wiki_writer import (
    atomic_write,
    compile_insight,
    log_evolution,
    sanitize_pattern_name,
    update_catalog,
)

# ---------------------------------------------------------------------------
# sanitize_pattern_name
# ---------------------------------------------------------------------------


def test_sanitize_pattern_name_lowercases_and_replaces_punctuation():
    assert sanitize_pattern_name("Pick Up The Cup!") == "pick_up_the_cup_"


def test_sanitize_pattern_name_does_not_use_dunder_import():
    """Matches the same anti-pattern check already applied to
    event_broker.py's publish_event: no __import__ for stdlib imports."""
    source = inspect.getsource(wiki_writer)
    assert "__import__" not in source


def test_sanitize_pattern_name_falls_back_to_unknown_for_empty_query():
    assert sanitize_pattern_name("   ") == "unknown"


# ---------------------------------------------------------------------------
# atomic_write
# ---------------------------------------------------------------------------


def test_atomic_write_creates_file_and_parent_dirs(tmp_path):
    target = tmp_path / "nested" / "file.md"
    atomic_write(target, "hello")
    assert target.read_text() == "hello"


def test_atomic_write_leaves_no_tmp_file_behind(tmp_path):
    target = tmp_path / "file.md"
    atomic_write(target, "content")
    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []


def test_atomic_write_uses_unique_tmp_names():
    """Regression test: concurrent atomic_write calls targeting the same
    path must not share a predictable tmp filename, which previously let
    one writer's os.replace() race away the tmp file the other was using
    (crashing it with FileNotFoundError) or silently drop its write."""
    source = inspect.getsource(atomic_write)
    assert "uuid" in source, "atomic_write must use a unique tmp filename"


# ---------------------------------------------------------------------------
# compile_insight
# ---------------------------------------------------------------------------


def test_compile_insight_escapes_pipe_in_table_cells():
    """A literal '|' in a trajectory action must be escaped, or it reads as
    an extra column delimiter and corrupts the markdown table structure."""
    failed_traj = [{"action": "take a | b from drawer"}]
    expert_traj = [{"action": "open drawer"}]
    md = compile_insight("do the thing", failed_traj, expert_traj, edit_path=[])
    row = next(line for line in md.splitlines() if line.startswith("| 1 |"))
    assert row == "| 1 | `take a \\| b from drawer` | `open drawer` |"


def test_compile_insight_groups_edit_operations():
    edit_path = [
        {"type": "INSERTION", "raw_action": "open drawer"},
        {"type": "DELETION", "raw_action": "open box"},
        {"type": "RELABELING", "raw_action": "take key", "target_action": "take card"},
    ]
    md = compile_insight("q", [], [], edit_path)
    assert "### Actions to Add" in md
    assert "### Actions to Avoid" in md
    assert "### Actions to Replace" in md
    assert "`open drawer`" in md
    assert "`take key` → `take card`" in md


# ---------------------------------------------------------------------------
# update_catalog — regression coverage for the timestamp-poisoned dedup bug
# ---------------------------------------------------------------------------


def test_update_catalog_creates_index_with_entry(tmp_path):
    update_catalog(tmp_path, "my_pattern", "my query", "2026-01-01T00:00:00+00:00")
    content = (tmp_path / "index.md").read_text()
    assert "**my_pattern**" in content


def test_update_catalog_does_not_duplicate_on_repeat_calls_with_different_timestamps(tmp_path):
    """Regression test: the old implementation deduplicated by comparing the
    full entry line (including the timestamp), which differs on every call
    and so never matched — this let every repeat call append a duplicate."""
    update_catalog(tmp_path, "my_pattern", "my query", "2026-01-01T00:00:00+00:00")
    update_catalog(tmp_path, "my_pattern", "my query", "2026-01-01T00:00:01+00:00")

    content = (tmp_path / "index.md").read_text()
    assert content.count("**my_pattern**") == 1


def test_update_catalog_allows_distinct_patterns(tmp_path):
    update_catalog(tmp_path, "pattern_a", "query a", "2026-01-01T00:00:00+00:00")
    update_catalog(tmp_path, "pattern_b", "query b", "2026-01-01T00:00:01+00:00")

    content = (tmp_path / "index.md").read_text()
    assert "**pattern_a**" in content
    assert "**pattern_b**" in content


def test_update_catalog_escapes_a_backtick_in_the_query(tmp_path):
    """Regression guard: an unescaped backtick in `query` breaks the
    entry line's single inline-code span (`` `{query}` ``), which used
    to corrupt the pattern-list line parser (in the original project's
    evolution service, not in this repository) into silently dropping the entry entirely."""
    update_catalog(tmp_path, "my_pattern", "use `sudo` carefully", "2026-01-01T00:00:00+00:00")

    line = next(
        line
        for line in (tmp_path / "index.md").read_text().splitlines()
        if "**my_pattern**" in line
    )
    assert line.count("`") == 2
    assert "use 'sudo' carefully" in line


# ---------------------------------------------------------------------------
# log_evolution
# ---------------------------------------------------------------------------


def test_log_evolution_appends_every_call_without_deduplicating(tmp_path):
    log_evolution(tmp_path, "my_pattern", "my query", "2026-01-01T00:00:00+00:00", edit_count=2)
    log_evolution(tmp_path, "my_pattern", "my query", "2026-01-01T00:00:01+00:00", edit_count=3)

    content = (tmp_path / "evolution.md").read_text()
    assert content.count("pattern=`my_pattern`") == 2
    assert "edits=2" in content
    assert "edits=3" in content
