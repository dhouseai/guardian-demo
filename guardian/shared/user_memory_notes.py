# component: shared_mimo_hub
# role: active_consumer_memory_topic_and_profile_notes
# consumes: guardian/shared/user_memory_rules.py, guardian/shared/user_memory_store.py,
#           guardian/shared/wiki_writer.py
# produces: UserMemoryNotes (a base of user_memory.UserMemoryEngine)
# db_role: posix_atomic_files

"""The memory pyramid's derived notes (HERA-018), split out of
user_memory.py (D-1a): topics/{topic_slug}.md, capped at 20 files, and
profile.md, capped at 2000 characters (Active Memory Paradigm), both
regenerated from the records and written through wiki_writer.atomic_write,
plus the read helpers behind the /memory/* REST endpoints.
"""

from collections import defaultdict
from typing import Dict, List, Optional

from guardian.shared.user_memory_rules import (
    _MAX_TOPIC_FILES,
    _PROFILE_CHAR_BUDGET,
    _PROFILE_SECTION_TITLES,
    _PROFILE_TYPES,
    _topic_keyword,
)
from guardian.shared.user_memory_store import UserMemoryStore
from guardian.shared.wiki_writer import atomic_write


class UserMemoryNotes(UserMemoryStore):
    # ------------------------------------------------------------------
    # Topic tracks
    # ------------------------------------------------------------------

    def update_topic_tracks(self, tenant_id: str, user_id: str) -> list:
        records = [
            r for r in self._load_records(tenant_id, user_id)
            if r["reconciliation_state"] != "purged"
        ]
        topic_groups: Dict[str, List[dict]] = defaultdict(list)
        for record in records:
            topic_groups[_topic_keyword(record["content"])].append(record)

        topics_dir = self._topics_dir(tenant_id, user_id)
        topics_dir.mkdir(parents=True, exist_ok=True)

        for existing_file in topics_dir.glob("*.md"):
            if existing_file.stem not in topic_groups:
                existing_file.unlink()

        while len(topic_groups) > _MAX_TOPIC_FILES:
            # Ascending by most-recent activity: index 0 is the
            # least-recently-updated topic (to evict), index -1 is the
            # most-recently-updated one (to fold it into).
            ordered = sorted(
                topic_groups.items(), key=lambda kv: max(r["updated_at_ms"] for r in kv[1])
            )
            oldest_slug, oldest_records = ordered[0]
            newest_slug, newest_records = ordered[-1]
            topic_groups[newest_slug] = newest_records + oldest_records
            del topic_groups[oldest_slug]
            stale_path = topics_dir / f"{oldest_slug}.md"
            if stale_path.exists():
                stale_path.unlink()

        written_slugs = []
        for slug, group_records in topic_groups.items():
            atomic_write(
                topics_dir / f"{slug}.md", self._render_topic_markdown(slug, group_records)
            )
            written_slugs.append(slug)
        return sorted(written_slugs)

    @staticmethod
    def _render_topic_markdown(slug: str, records: List[dict]) -> str:
        ordered = sorted(records, key=lambda r: (-r["priority_score"], -r["updated_at_ms"]))
        lines = [f"# Topic: {slug}", ""]
        lines.extend(f"- [{r['type']}] {r['content']}" for r in ordered)
        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # User profile
    # ------------------------------------------------------------------

    def refresh_user_profile(self, tenant_id: str, user_id: str) -> str:
        records = [
            r
            for r in self._load_records(tenant_id, user_id)
            if r["reconciliation_state"] != "purged" and r["type"] in _PROFILE_TYPES
        ]
        items = sorted(records, key=lambda r: (-r["priority_score"], -r["updated_at_ms"]))

        content = self._render_profile(items)
        while len(content) > _PROFILE_CHAR_BUDGET and items:
            items.pop()
            content = self._render_profile(items)

        atomic_write(self._profile_path(tenant_id, user_id), content)
        return content

    @staticmethod
    def _render_profile(items: List[dict]) -> str:
        sections = []
        for record_type in _PROFILE_TYPES:
            type_items = [r for r in items if r["type"] == record_type]
            if not type_items:
                continue
            sections.append(f"## {_PROFILE_SECTION_TITLES[record_type]}")
            sections.extend(f"- {r['content']}" for r in type_items)
            sections.append("")
        body = "\n".join(sections).strip()
        return f"# User Profile\n\n{body}\n" if body else "# User Profile\n"

    # ------------------------------------------------------------------
    # Read helpers backing the /memory/* REST endpoints
    # ------------------------------------------------------------------

    def read_profile(self, tenant_id: str, user_id: str) -> str:
        path = self._profile_path(tenant_id, user_id)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def read_topic_tracks(self, tenant_id: str, user_id: str) -> Dict[str, str]:
        """Slug -> markdown content for every current topic note — the
        read-only counterpart to update_topic_tracks, for callers (e.g.
        query_pipeline.py's Milestone 19 context injection) that just
        need the already-synthesized notes rather than regenerating
        them."""
        topics_dir = self._topics_dir(tenant_id, user_id)
        if not topics_dir.exists():
            return {}
        return {
            path.stem: path.read_text(encoding="utf-8") for path in sorted(topics_dir.glob("*.md"))
        }

    def list_records(self, tenant_id: str, user_id: str, record_type: Optional[str] = None) -> list:
        records = [
            r for r in self._load_records(tenant_id, user_id)
            if r["reconciliation_state"] != "purged"
        ]
        if record_type is not None:
            records = [r for r in records if r["type"] == record_type]
        return records
