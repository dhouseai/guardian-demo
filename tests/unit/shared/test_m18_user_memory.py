# component: shared_test_suite
# role: milestone_18_integration_verification_gate
# consumes: guardian/shared/user_memory.py
# produces: pytest_results
# db_role: none

"""Milestone 18 integration test suite (HERA-018-SUB-0..3).

Covers UserMemoryEngine's turn-record extraction, 4-way reconciliation
(store/skip/update/merge), topic-track synthesis (<=20 files),
user-profile synthesis (<=2000 chars), atomic file conventions
(SDAIP-S Law #10), and purge (Right-to-be-Forgotten).
"""

import json
import sqlite3

import pytest

from guardian.shared.protobuf_verifier import validate_protobuf_message
from guardian.shared.user_memory import UserMemoryEngine, _record_to_proto
from guardian.shared.user_workspace_pb2 import MemoryRecordProto, MemoryRecordType

TENANT = "tenant_1"
USER = "user_1"


@pytest.fixture
def engine(tmp_path):
    return UserMemoryEngine(workspace_root=str(tmp_path))


class TestSchemaValidation:
    def test_memory_record_proto_validates_via_protobuf_verifier(self):
        record = MemoryRecordProto(
            record_id="r1",
            type=MemoryRecordType.MEMORY_RECORD_TYPE_FACT,
            content="My name is Alex.",
            source_message_ids=["m1"],
            priority_score=60,
            created_at_ms=1000,
            updated_at_ms=1000,
            reconciliation_state="active",
        )
        validate_protobuf_message(record)  # must not raise

    def test_record_to_proto_round_trips_a_dict_record(self):
        record = {
            "record_id": "r1",
            "type": "PREFERENCE",
            "content": "I like hiking.",
            "source_message_ids": ["m1"],
            "priority_score": 70,
            "created_at_ms": 1000,
            "updated_at_ms": 1000,
            "reconciliation_state": "active",
            "metadata_json": "{}",
        }
        validate_protobuf_message(_record_to_proto(record))  # must not raise


class TestExtractTurnRecords:
    def test_extracts_a_fact_from_the_user_message(self, engine):
        records = engine.extract_turn_records(
            {"turn_id": "t1", "user_message_id": "m1", "user_message": "My name is Alex."}
        )
        assert len(records) == 1
        assert records[0]["type"] == "FACT"
        assert records[0]["content"] == "My name is Alex."
        assert records[0]["source_message_ids"] == ["m1"]

    def test_extracts_an_instruction(self, engine):
        records = engine.extract_turn_records(
            {"turn_id": "t1", "user_message_id": "m1", "user_message": "Always reply in French."}
        )
        assert len(records) == 1
        assert records[0]["type"] == "INSTRUCTION"

    def test_extracts_a_preference(self, engine):
        records = engine.extract_turn_records(
            {"turn_id": "t1", "user_message_id": "m1", "user_message": "I like hiking on weekends."}
        )
        assert len(records) == 1
        assert records[0]["type"] == "PREFERENCE"

    def test_extracts_an_event(self, engine):
        records = engine.extract_turn_records(
            {"turn_id": "t1", "user_message_id": "m1", "user_message": "I have a meeting tomorrow."}
        )
        assert len(records) == 1
        assert records[0]["type"] == "EVENT"

    def test_ignores_sentences_with_no_classification_signal(self, engine):
        records = engine.extract_turn_records(
            {"turn_id": "t1", "user_message_id": "m1", "user_message": "That sounds interesting."}
        )
        assert records == []

    def test_does_not_misclassify_first_person_always_never_as_instruction(self, engine):
        """Regression guard: bare always/never used to match anywhere in
        the sentence, so autobiographical statements like these were
        wrongly filed as standing directives in profile.md's
        Instructions section instead of being left unclassified/FACT."""
        records = engine.extract_turn_records(
            {
                "turn_id": "t1",
                "user_message_id": "m1",
                "user_message": "I never learned to swim. I always work from home on Fridays.",
            }
        )
        assert all(r["type"] != "INSTRUCTION" for r in records)

    def test_sentence_initial_always_never_is_still_an_instruction(self, engine):
        records = engine.extract_turn_records(
            {"turn_id": "t1", "user_message_id": "m1", "user_message": "Always reply in French."}
        )
        assert len(records) == 1
        assert records[0]["type"] == "INSTRUCTION"

    def test_extracts_from_both_user_and_agent_messages(self, engine):
        records = engine.extract_turn_records(
            {
                "turn_id": "t1",
                "user_message_id": "m1",
                "user_message": "I prefer tea over coffee.",
                "agent_message_id": "m2",
                "agent_message": "Always store user preferences.",
            }
        )
        types = {r["type"] for r in records}
        assert types == {"PREFERENCE", "INSTRUCTION"}

    def test_every_extracted_record_has_a_valid_priority_score_and_state(self, engine):
        records = engine.extract_turn_records(
            {"turn_id": "t1", "user_message_id": "m1", "user_message": "I love climbing."}
        )
        record = records[0]
        assert 0 <= record["priority_score"] <= 100
        assert record["reconciliation_state"] == "active"
        assert record["created_at_ms"] == record["updated_at_ms"]


class TestReconcileRecordsFourWay:
    def _candidate(self, record_type, content, message_id="m1", priority=60):
        return {
            "record_id": "cand_" + content[:8],
            "type": record_type,
            "content": content,
            "source_message_ids": [message_id],
            "priority_score": priority,
            "created_at_ms": 1000,
            "updated_at_ms": 1000,
            "reconciliation_state": "active",
            "metadata_json": "{}",
        }

    def test_store_persists_a_new_unique_record(self, engine):
        result = engine.reconcile_records(
            TENANT, USER, [self._candidate("FACT", "My name is Alex.")]
        )
        assert len(result["stored"]) == 1
        assert result["skipped"] == []
        assert result["updated"] == []

        persisted = engine._load_records(TENANT, USER)
        assert len(persisted) == 1
        assert persisted[0]["content"] == "My name is Alex."

    def test_skip_discards_an_exact_duplicate(self, engine):
        engine.reconcile_records(TENANT, USER, [self._candidate("FACT", "My name is Alex.")])
        result = engine.reconcile_records(
            TENANT, USER, [self._candidate("FACT", "My name is Alex.", message_id="m2")]
        )
        assert result["stored"] == []
        assert len(result["skipped"]) == 1
        assert engine._load_records(TENANT, USER).__len__() == 1

    def test_update_replaces_outdated_record_and_unions_source_message_ids(self, engine):
        engine.reconcile_records(
            TENANT, USER, [self._candidate("FACT", "I work at Acme Corp", message_id="m1")]
        )
        result = engine.reconcile_records(
            TENANT,
            USER,
            [self._candidate("FACT", "I work at Acme Corp as an engineer", message_id="m2")],
        )
        assert len(result["updated"]) == 1
        updated = result["updated"][0]
        assert updated["content"] == "I work at Acme Corp as an engineer"
        assert set(updated["source_message_ids"]) == {"m1", "m2"}

        persisted = engine._load_records(TENANT, USER)
        assert len(persisted) == 1  # old record superseded in place, not duplicated

    def test_merge_combines_complementary_records_sharing_a_subject(self, engine):
        result = engine.reconcile_records(
            TENANT,
            USER,
            [
                self._candidate("PREFERENCE", "I like hiking trails", message_id="m1"),
                self._candidate("PREFERENCE", "I like hiking mountains", message_id="m2"),
            ],
        )
        assert len(result["merged"]) == 1
        assert len(result["stored"]) == 1
        merged_record = result["stored"][0]
        assert "trails" in merged_record["content"] and "mountains" in merged_record["content"]
        assert set(merged_record["source_message_ids"]) == {"m1", "m2"}

    def test_distinct_facts_sharing_a_generic_opening_are_stored_separately_not_overwritten(
        self, engine
    ):
        """Regression guard: matching on just the first 3 normalized
        words used to treat "I own a car in Texas." as an update to the
        unrelated "I own a house in Texas.", silently discarding the
        house fact. Neither is a word-for-word prefix of the other, so
        both must survive as separate stored records."""
        engine.reconcile_records(
            TENANT, USER, [self._candidate("FACT", "I own a house in Texas", message_id="m1")]
        )
        result = engine.reconcile_records(
            TENANT, USER, [self._candidate("FACT", "I own a car in Texas", message_id="m2")]
        )
        assert len(result["stored"]) == 1
        assert result["updated"] == []

        persisted = engine._load_records(TENANT, USER)
        assert len(persisted) == 2
        contents = {r["content"] for r in persisted}
        assert contents == {"I own a house in Texas", "I own a car in Texas"}

    def test_every_reconciled_record_validates_against_memory_record_proto(self, engine):
        result = engine.reconcile_records(
            TENANT, USER, [self._candidate("INSTRUCTION", "Always be concise.")]
        )
        validate_protobuf_message(_record_to_proto(result["stored"][0]))  # must not raise

    def test_reconciled_records_are_persisted_to_sqlite_wal_db(self, engine):
        engine.reconcile_records(TENANT, USER, [self._candidate("FACT", "My name is Alex.")])
        db_path = engine._records_db_path(TENANT, USER)
        assert db_path.exists()
        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert mode.lower() == "wal"
            rows = conn.execute("SELECT record_id, content FROM memory_records").fetchall()
        finally:
            conn.close()
        assert len(rows) == 1


class TestTopicsAndProfile:
    def _reconcile(self, engine, record_type, content, message_id="m1"):
        candidate = {
            "record_id": "cand_" + content[:8] + message_id,
            "type": record_type,
            "content": content,
            "source_message_ids": [message_id],
            "priority_score": 60,
            "created_at_ms": 1000,
            "updated_at_ms": 1000,
            "reconciliation_state": "active",
            "metadata_json": "{}",
        }
        return engine.reconcile_records(TENANT, USER, [candidate])

    def test_update_topic_tracks_writes_markdown_files_under_topics_dir(self, engine):
        self._reconcile(engine, "FACT", "My name is Alex.")
        slugs = engine.update_topic_tracks(TENANT, USER)

        assert len(slugs) >= 1
        topics_dir = engine._topics_dir(TENANT, USER)
        for slug in slugs:
            assert (topics_dir / f"{slug}.md").exists()

    def test_read_topic_tracks_returns_slug_to_content_without_writing(self, engine):
        self._reconcile(engine, "FACT", "My name is Alex.")
        slugs = engine.update_topic_tracks(TENANT, USER)

        tracks = engine.read_topic_tracks(TENANT, USER)
        assert set(tracks.keys()) == set(slugs)
        assert "Alex" in "\n".join(tracks.values())

    def test_read_topic_tracks_is_empty_before_any_topics_exist(self, engine):
        assert engine.read_topic_tracks(TENANT, USER) == {}

    def test_topic_file_count_is_capped_at_twenty(self, engine):
        # Each record's content opens with a distinct first-4+-char word
        # (Widget0, Widget1, ...) so _topic_keyword assigns each its own
        # topic slug instead of every record colliding on a shared word
        # like "unique" — otherwise this test would trivially pass with
        # a single topic file and never actually exercise the cap.
        for i in range(25):
            self._reconcile(
                engine, "FACT", f"Widget{i} is a distinctive thing I own today", message_id=f"m{i}"
            )
        slugs = engine.update_topic_tracks(TENANT, USER)

        assert len(slugs) <= 20
        topic_files = list(engine._topics_dir(TENANT, USER).glob("*.md"))
        assert len(topic_files) <= 20

    def test_topic_eviction_merges_the_oldest_into_the_most_recently_active_topic(self, engine):
        """Regression guard: the eviction loop used to merge the
        least-recently-updated topic into the SECOND-least-recently-
        updated one (an off-by-one on the ascending sort) instead of the
        genuinely most-recently-active topic, so stale content kept
        consolidating into other stale topics rather than the live one."""
        records = [
            {
                "record_id": f"r{i}",
                "type": "FACT",
                "content": f"Gadget{i} is something distinctive I own",
                "source_message_ids": [f"m{i}"],
                "priority_score": 60,
                "created_at_ms": i,
                "updated_at_ms": i,  # record 0 is the oldest, record 20 the newest
                "reconciliation_state": "active",
                "metadata_json": "{}",
            }
            for i in range(21)
        ]
        engine._save_records(TENANT, USER, records)

        slugs = engine.update_topic_tracks(TENANT, USER)
        assert len(slugs) == 20

        topics_dir = engine._topics_dir(TENANT, USER)
        assert not (topics_dir / "gadget0.md").exists()

        newest_topic_content = (topics_dir / "gadget20.md").read_text(encoding="utf-8")
        assert "Gadget20" in newest_topic_content
        assert "Gadget0 " in newest_topic_content  # oldest topic folded in here, not dropped

    def test_topic_notes_use_tmp_fsync_and_os_replace(self, engine, monkeypatch):
        replace_calls = []
        import os

        original_replace = os.replace

        def spy_replace(src, dst):
            replace_calls.append((src, dst))
            return original_replace(src, dst)

        # user_memory.py delegates its atomic writes to wiki_writer.atomic_write
        # (the repo's shared tmp+fsync+os.replace helper); os is a process-wide
        # module singleton, so patching os.replace here intercepts that call
        # regardless of which module's `import os` invokes it.
        monkeypatch.setattr(os, "replace", spy_replace)

        self._reconcile(engine, "FACT", "My name is Alex.")
        engine.update_topic_tracks(TENANT, USER)

        assert len(replace_calls) >= 1
        for src, _dst in replace_calls:
            assert src.endswith(".tmp")
        for topic_file in engine._topics_dir(TENANT, USER).glob("*"):
            assert not topic_file.name.endswith(".tmp")

    def test_refresh_user_profile_writes_profile_md_under_user_directory(self, engine):
        self._reconcile(engine, "FACT", "My name is Alex.")
        content = engine.refresh_user_profile(TENANT, USER)

        profile_path = engine._profile_path(TENANT, USER)
        assert profile_path.exists()
        assert profile_path.read_text(encoding="utf-8") == content
        assert "Alex" in content

    def test_refresh_user_profile_enforces_the_2000_char_budget(self, engine):
        for i in range(80):
            self._reconcile(
                engine,
                "FACT",
                f"I own a distinct collectible item number {i} with a long descriptive name",
                message_id=f"m{i}",
            )
        content = engine.refresh_user_profile(TENANT, USER)
        assert len(content) <= 2000

    def test_profile_uses_posix_atomic_replace(self, engine):
        self._reconcile(engine, "FACT", "My name is Alex.")
        engine.refresh_user_profile(TENANT, USER)
        profile_path = engine._profile_path(TENANT, USER)
        assert not profile_path.with_suffix(".md.tmp").exists()


class TestPurgeUserMemory:
    def _reconcile(self, engine, record_type, content, message_id="m1"):
        candidate = {
            "record_id": "cand_" + content[:8] + message_id,
            "type": record_type,
            "content": content,
            "source_message_ids": [message_id],
            "priority_score": 60,
            "created_at_ms": 1000,
            "updated_at_ms": 1000,
            "reconciliation_state": "active",
            "metadata_json": "{}",
        }
        return engine.reconcile_records(TENANT, USER, [candidate])

    def test_purge_specific_record_ids_marks_them_purged_not_deleted(self, engine):
        result = self._reconcile(engine, "FACT", "My name is Alex.")
        record_id = result["stored"][0]["record_id"]

        purge_result = engine.purge_user_memory(TENANT, USER, target_record_ids=[record_id])
        assert purge_result["purged_count"] == 1

        persisted = engine._load_records(TENANT, USER)
        assert len(persisted) == 1
        assert persisted[0]["reconciliation_state"] == "purged"
        assert record_id not in [r["record_id"] for r in engine.list_records(TENANT, USER)]

    def test_purge_all_deletes_all_user_memory_files(self, engine):
        self._reconcile(engine, "FACT", "My name is Alex.")
        engine.update_topic_tracks(TENANT, USER)
        engine.refresh_user_profile(TENANT, USER)

        purge_result = engine.purge_user_memory(TENANT, USER, purge_all=True)
        assert purge_result["purged_count"] == 1
        assert not engine._records_jsonl_path(TENANT, USER).exists()
        assert engine.list_records(TENANT, USER) == []

        # Regression guard: purge_all's cascade used to unconditionally
        # call update_topic_tracks/refresh_user_profile right after
        # deleting these same files, immediately recreating empty stubs
        # and contradicting "deletes all user memory files".
        assert not engine._profile_path(TENANT, USER).exists()
        assert list(engine._topics_dir(TENANT, USER).glob("*.md")) == []

    def test_purge_cascades_to_topic_tracks_and_profile(self, engine):
        result = self._reconcile(engine, "FACT", "My name is Alex.")
        engine.update_topic_tracks(TENANT, USER)
        engine.refresh_user_profile(TENANT, USER)
        record_id = result["stored"][0]["record_id"]

        engine.purge_user_memory(TENANT, USER, target_record_ids=[record_id])

        assert "Alex" not in engine.read_profile(TENANT, USER)
        for topic_file in engine._topics_dir(TENANT, USER).glob("*.md"):
            assert "Alex" not in topic_file.read_text(encoding="utf-8")
