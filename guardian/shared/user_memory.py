# component: shared_mimo_hub
# role: active_consumer_memory_pyramid_engine
# consumes: guardian/shared/user_memory_rules.py, guardian/shared/user_memory_notes.py,
#           guardian/shared/protobuf_verifier.py
# produces: UserMemoryEngine (and re-exports user_memory_rules' names)
# db_role: sqlite_wal_and_posix_atomic_files

"""Active Consumer Memory Pyramid Engine (HERA-018).

Transforms raw conversation turns into a multi-granularity, temporal
memory hierarchy under a single user's workspace:

    records/records.jsonl + records/state.db  — atomic memory records,
        4-way reconciled (store/skip/update/merge) on every turn.
    topics/{topic_slug}.md                    — narrative topic notes,
        capped at 20 files (Active Memory Paradigm).
    profile.md                                — global summary, capped
        at 2000 characters (Active Memory Paradigm).

Mirrors existing repo conventions rather than inventing new ones:
workspace_provisioner.py's SQLite WAL PRAGMA + table-init pattern for
records/state.db, and query_api_state.py's tmp-file + fsync +
os.replace idiom (SDAIP-S Law #10) for every topics/*.md and profile.md
write. extract_turn_records/reconcile_records use deterministic
regex/keyword heuristics rather than an LLM call, the same posture
data_proxy.py's PIIRedactor already takes for this repo's other
text-classification module.

Split by responsibility (D-1a), with this module as the facade that keeps
every old name importable from here: user_memory_rules.py holds the
heuristics and limits, user_memory_store.py the paths and record I/O,
user_memory_notes.py the topic and profile notes and the read helpers.
This module keeps extraction, reconciliation and purge.
"""

import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from guardian.shared.protobuf_verifier import validate_protobuf_message
from guardian.shared.user_memory_notes import UserMemoryNotes
from guardian.shared.user_memory_rules import (
    _EVENT_RE,
    _FACT_RE,
    _INSTRUCTION_RE,
    _MAX_TOPIC_FILES,
    _PREFERENCE_RE,
    _PRIORITY_BY_TYPE,
    _PROFILE_CHAR_BUDGET,
    _PROFILE_SECTION_TITLES,
    _PROFILE_TYPES,
    _STOPWORDS,
    _TYPE_TO_ENUM,
    _classify_sentence,
    _is_elaboration,
    _normalize,
    _record_to_proto,
    _split_sentences,
    _subject_key,
    _topic_keyword,
)

__all__ = [  # the engine, and the module-level names user_memory.py had before the split
    "UserMemoryEngine", "_EVENT_RE", "_FACT_RE", "_INSTRUCTION_RE", "_MAX_TOPIC_FILES",
    "_PREFERENCE_RE", "_PRIORITY_BY_TYPE", "_PROFILE_CHAR_BUDGET", "_PROFILE_SECTION_TITLES",
    "_PROFILE_TYPES", "_STOPWORDS", "_TYPE_TO_ENUM", "_classify_sentence", "_is_elaboration",
    "_normalize", "_record_to_proto", "_split_sentences", "_subject_key", "_topic_keyword",
]


class UserMemoryEngine(UserMemoryNotes):
    def __init__(self, workspace_root: str, redis_client=None):
        self._workspace_root = Path(workspace_root)
        self.redis_client = redis_client

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def extract_turn_records(self, conversation_turn: dict) -> list:
        records = []
        for message_key, message_id_key, origin in (
            ("user_message", "user_message_id", "user"),
            ("agent_message", "agent_message_id", "agent"),
        ):
            text = conversation_turn.get(message_key)
            if not text:
                continue
            message_id = (
                conversation_turn.get(message_id_key) or conversation_turn.get("turn_id", "")
            )
            for sentence in _split_sentences(text):
                record_type = _classify_sentence(sentence)
                if record_type is None:
                    continue
                now_ms = int(time.time() * 1000)
                records.append(
                    {
                        "record_id": uuid.uuid4().hex,
                        "type": record_type,
                        "content": sentence,
                        "source_message_ids": [message_id] if message_id else [],
                        "priority_score": _PRIORITY_BY_TYPE[record_type],
                        "created_at_ms": now_ms,
                        "updated_at_ms": now_ms,
                        "reconciliation_state": "active",
                        "metadata_json": json.dumps(
                            {"turn_id": conversation_turn.get("turn_id", ""), "origin": origin}
                        ),
                    }
                )
        return records

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def reconcile_records(self, tenant_id: str, user_id: str, candidate_records: list) -> dict:
        existing = self._load_records(tenant_id, user_id)
        active_existing = [r for r in existing if r["reconciliation_state"] == "active"]

        merged_candidates, merged_log = self._merge_candidates(candidate_records)

        result: Dict[str, list] = {"stored": [], "skipped": [], "updated": [], "merged": merged_log}
        touched: List[Dict[str, Any]] = []

        for candidate in merged_candidates:
            validate_protobuf_message(_record_to_proto(candidate))

            norm_content = _normalize(candidate["content"])
            record_type = candidate["type"]

            exact_match = next(
                (
                    r
                    for r in active_existing
                    if r["type"] == record_type and _normalize(r["content"]) == norm_content
                ),
                None,
            )
            if exact_match is not None:
                result["skipped"].append(
                    {
                        "record_id": candidate["record_id"],
                        "reason": "duplicate",
                        "existing_record_id": exact_match["record_id"],
                    }
                )
                continue

            # An elaboration match (not just a shared 3-word subject
            # prefix) against the PERSISTED store — see _is_elaboration's
            # docstring for why the two checks need different strictness.
            subject_match = next(
                (
                    r
                    for r in active_existing
                    if r["type"] == record_type
                    and _is_elaboration(r["content"], candidate["content"])
                ),
                None,
            )
            if subject_match is not None:
                subject_match["content"] = candidate["content"]
                subject_match["source_message_ids"] = sorted(
                    set(subject_match["source_message_ids"]) | set(candidate["source_message_ids"])
                )
                subject_match["priority_score"] = max(
                    subject_match["priority_score"], candidate["priority_score"]
                )
                subject_match["updated_at_ms"] = candidate["updated_at_ms"]
                result["updated"].append(subject_match)
                touched.append(subject_match)
                continue

            active_existing.append(candidate)
            existing.append(candidate)
            result["stored"].append(candidate)
            touched.append(candidate)

        self._save_records(tenant_id, user_id, existing)
        if touched:
            self._persist_records_to_db(tenant_id, user_id, touched)
        return result

    def _merge_candidates(self, candidates: list):
        groups: Dict[tuple, List[dict]] = defaultdict(list)
        order: List[tuple] = []
        for candidate in candidates:
            key = (candidate["type"], _subject_key(candidate["content"]))
            if key not in groups:
                order.append(key)
            groups[key].append(candidate)

        merged: List[dict] = []
        merged_log: List[dict] = []
        for key in order:
            group = groups[key]
            record_type, subject = key
            if len(group) == 1 or not subject:
                merged.extend(group)
                continue

            deduped: Dict[str, dict] = {}
            for item in group:
                norm = _normalize(item["content"])
                deduped.setdefault(norm, item)
            deduped_group = list(deduped.values())
            if len(deduped_group) == 1:
                merged.append(deduped_group[0])
                continue

            consolidated = {
                "record_id": uuid.uuid4().hex,
                "type": record_type,
                "content": "; ".join(item["content"] for item in deduped_group),
                "source_message_ids": sorted(
                    {mid for item in deduped_group for mid in item["source_message_ids"]}
                ),
                "priority_score": max(item["priority_score"] for item in deduped_group),
                "created_at_ms": min(item["created_at_ms"] for item in deduped_group),
                "updated_at_ms": max(item["updated_at_ms"] for item in deduped_group),
                "reconciliation_state": "active",
                "metadata_json": json.dumps(
                    {"merged_from": [item["record_id"] for item in deduped_group]}
                ),
            }
            merged.append(consolidated)
            merged_log.append(
                {
                    "merged_record_id": consolidated["record_id"],
                    "source_record_ids": [item["record_id"] for item in deduped_group],
                }
            )
        return merged, merged_log

    # ------------------------------------------------------------------
    # Purge (Right-to-be-Forgotten)
    # ------------------------------------------------------------------

    def purge_user_memory(
        self, tenant_id: str, user_id: str, target_record_ids: list = None, purge_all: bool = False
    ) -> dict:
        if purge_all:
            records = self._load_records(tenant_id, user_id)
            purged_count = sum(1 for r in records if r["reconciliation_state"] != "purged")

            records_path = self._records_jsonl_path(tenant_id, user_id)
            if records_path.exists():
                records_path.unlink()
            profile_path = self._profile_path(tenant_id, user_id)
            if profile_path.exists():
                profile_path.unlink()
            topics_dir = self._topics_dir(tenant_id, user_id)
            if topics_dir.exists():
                for topic_file in topics_dir.glob("*.md"):
                    topic_file.unlink()
            self._delete_all_record_rows(tenant_id, user_id)
        else:
            target_ids = set(target_record_ids or [])
            records = self._load_records(tenant_id, user_id)
            purged = []
            purged_count = 0
            now_ms = int(time.time() * 1000)
            for record in records:
                if record["record_id"] in target_ids and record["reconciliation_state"] != "purged":
                    record["reconciliation_state"] = "purged"
                    record["updated_at_ms"] = now_ms
                    purged.append(record)
                    purged_count += 1
            self._save_records(tenant_id, user_id, records)
            if purged:
                self._persist_records_to_db(tenant_id, user_id, purged)

            # Cascade: regenerate topics/profile.md to reflect the
            # now-excluded purged record(s). Skipped for purge_all above
            # — every file was just deleted outright, and immediately
            # regenerating empty topics/*.md + profile.md stubs would
            # contradict "deletes all user memory files" the moment this
            # call returns.
            self.update_topic_tracks(tenant_id, user_id)
            self.refresh_user_profile(tenant_id, user_id)
        return {"purged_count": purged_count}
