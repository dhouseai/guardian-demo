# component: shared_mimo_hub
# role: wiki_persistence_unit
# consumes: none
# produces: WikiWriter
# db_role: file_backed_markdown_write

"""Wiki persistence utilities for pattern catalog and evolution tracking."""

import os
import re
import uuid
from pathlib import Path
from typing import Dict, List


def sanitize_pattern_name(query: str) -> str:
    """Derive a safe POSIX filename from the query."""
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", query.strip().lower())
    return name[:80] or "unknown"


def atomic_write(path: Path, content: str) -> None:
    """POSIX atomic replace via tmp + os.replace.

    The tmp filename includes a random suffix so concurrent writers to the
    same target path never share a tmp file — a shared, predictable tmp
    name lets one writer's os.replace() race away the tmp file another
    writer is still using, crashing it with FileNotFoundError.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
    except Exception:
        if tmp.exists():
            try:
                os.remove(str(tmp))
            except OSError:
                pass
        raise


def _escape_table_cell(text: str) -> str:
    """Escape pipe characters so user-controlled text can't break a
    markdown table's column structure."""
    return text.replace("|", "\\|")


def _escape_inline_code(text: str) -> str:
    """A backtick inside a single-backtick inline-code span (like the
    `{query}` wrapper update_catalog's entry line uses below) closes
    that span early rather than being escaped by markdown — there's no
    in-span escape sequence for it. Replacing it with a visually close
    ASCII stand-in keeps the entry line on one well-formed inline-code
    span instead of corrupting it (and, for update_catalog specifically,
    keeps GET /evolution/patterns' own line parser from mis-splitting on
    an embedded backtick)."""
    return text.replace("`", "'")


def compile_insight(query: str, failed_traj: list, expert_traj: list, edit_path: list) -> str:
    """Compile a natural-language markdown insight from the alignment result."""
    lines = []
    lines.append(f"# Pattern: {query.strip()}")
    lines.append("")
    lines.append("## Task Description")
    lines.append(query.strip())
    lines.append("")

    # Correction instructions grouped by edit type.
    corrections: Dict[str, List[dict]] = {"ADD": [], "AVOID": [], "REPLACE": []}
    for op in edit_path:
        etype = op.get("type", "")
        if etype == "INSERTION":
            corrections["ADD"].append(op)
        elif etype == "DELETION":
            corrections["AVOID"].append(op)
        elif etype == "RELABELING":
            corrections["REPLACE"].append(op)

    lines.append("## Correction Instructions")
    if corrections["ADD"]:
        lines.append("### Actions to Add")
        for op in corrections["ADD"]:
            lines.append(f"- **Add**: `{op.get('raw_action', '')}`")
        lines.append("")
    if corrections["AVOID"]:
        lines.append("### Actions to Avoid")
        for op in corrections["AVOID"]:
            lines.append(f"- **Avoid**: `{op.get('raw_action', '')}`")
        lines.append("")
    if corrections["REPLACE"]:
        lines.append("### Actions to Replace")
        for op in corrections["REPLACE"]:
            target = op.get("target_action", "N/A")
            lines.append(f"- **Replace** `{op.get('raw_action', '')}` → `{target}`")
        lines.append("")

    # Evidence block citing exact step numbers.
    lines.append("## Evidence")
    lines.append("| Step | Action (Failed) | Action (Expert) |")
    lines.append("|------|-----------------|-----------------|")
    for i, step in enumerate(failed_traj, 1):
        failed_action = _escape_table_cell(step.get("action", ""))
        expert_action = _escape_table_cell(
            expert_traj[i - 1].get("action", "") if i <= len(expert_traj) else ""
        )
        lines.append(f"| {i} | `{failed_action}` | `{expert_action}` |")
    lines.append("")

    return "\n".join(lines)


def append_record(path: Path, record: str, header: str) -> None:
    """Atomically append one record (line) to a wiki markdown log,
    creating the file with `header` on first write. The shared tail end
    of update_catalog/log_evolution's atomic-append pattern, factored out
    so other callers
    don't need to reimplement read-existing-then-append-then-atomic_write
    themselves. Does not dedupe — callers that need that (like
    update_catalog) check for a repeat before calling this.
    """
    if path.exists():
        existing = path.read_text(encoding="utf-8").strip()
        content = (existing + "\n" + record) if existing else (header + record)
    else:
        content = header + record
    atomic_write(path, content)


def update_catalog(wiki_dir: Path, pattern_name: str, query: str, timestamp: str) -> None:
    """Append a new pattern entry to the wiki index catalog atomically.

    Deduplicates by pattern_name alone: the full entry line embeds a fresh
    timestamp on every call, so comparing full lines could never detect a
    repeat of the same pattern.
    """
    index_path = wiki_dir / "index.md"
    marker = f"**{pattern_name}**"
    entry = f"- {marker} — `{_escape_inline_code(query)}` (learned {timestamp})\n"

    if index_path.exists() and marker in index_path.read_text(encoding="utf-8"):
        return

    append_record(index_path, entry, "# Wiki Index\n\n## Learned Patterns\n")


def log_evolution(
    wiki_dir: Path, pattern_name: str, query: str, timestamp: str, edit_count: int
) -> None:
    """Append one record to the evolution log atomically."""
    evolution_path = wiki_dir / "evolution.md"
    record = f"- {timestamp} | pattern=`{pattern_name}` | query=`{query}` | edits={edit_count}\n"
    append_record(evolution_path, record, "# Evolution Record\n\n")
