# component: shared_mimo_hub
# role: query_memory_pyramid_turn_context
# consumes: guardian/shared/user_memory.py
# produces: turn_memory, build_memory_context, turn_record_groups, apply_turn_records
# db_role: posix_atomic_file_backed

"""The query pipeline's Active Memory Pyramid hooks (HERA-019-SUB-2), split
out of query_pipeline.py: the context injected before a turn's hops, and
the reconciliation of the turn's records after them. The pipeline calls
both only for an authenticated caller."""

import json
from pathlib import Path
from typing import Any, Optional, Tuple, Union

from guardian.shared.constants import L_OBS_MAX_CHARS
from guardian.shared.user_memory import UserMemoryEngine


def turn_memory(
    storage_dir: Optional[Union[str, Path]], tenant_id: str, user_id: str
) -> Tuple[UserMemoryEngine, str]:
    """An authenticated turn's memory engine and the context injected into
    it (build_memory_context). UserMemoryEngine interprets its root the
    same way AgenticDataProxy does (a workspace ROOT it nests
    memory/long_term/tenants/... under — see query_pipeline's storage_dir
    note), so it needs the same None -> repo-root default AgenticDataProxy
    applies internally, computed here since UserMemoryEngine itself
    requires a workspace_root."""
    memory_root = (
        Path(storage_dir) if storage_dir is not None else Path(__file__).resolve().parents[2]
    )
    memory_engine = UserMemoryEngine(workspace_root=str(memory_root))
    return memory_engine, build_memory_context(memory_engine, tenant_id, user_id)


def build_memory_context(memory_engine: UserMemoryEngine, tenant_id: str, user_id: str) -> str:
    """HERA-019-SUB-2 memory-pyramid context injection: the user's
    active profile.md and topic tracks, prepared ahead of tool
    execution. It is recorded on the retrieval step's metadata, where both
    the injection test and any future prompt-builder can read it from;
    the worker hop's prompt (summarize) doesn't include it."""
    profile_md = memory_engine.read_profile(tenant_id, user_id)
    topic_tracks = memory_engine.read_topic_tracks(tenant_id, user_id)
    topics_summary = "\n\n".join(topic_tracks.values()) if topic_tracks else "(none yet)"
    return (
        f"System Context: User Profile:\n{profile_md or '(none yet)'}\n\n"
        f"Relevant Topics:\n{topics_summary}"
    )


def turn_record_groups(
    memory_engine: UserMemoryEngine, session_id: str, step_id: int, query: str, results: Any
) -> Tuple[list, list]:
    """The turn's FACT/EVENT/INSTRUCTION/PREFERENCE records, split by where
    they came from: (from the user's message, from the agent's message).
    P4-SEC F16: the ACS Guardian decides each group's write separately, by
    its provenance (the user's own words, or retrieved text), before
    anything is written. Extracting writes nothing."""
    turn_records = memory_engine.extract_turn_records(
        {
            "turn_id": session_id,
            "user_message_id": f"{session_id}_user_{step_id}",
            "user_message": query,
            "agent_message_id": f"{session_id}_agent_{step_id}",
            "agent_message": json.dumps(results)[:L_OBS_MAX_CHARS],
        }
    )
    by_user, by_agent = [], []
    for record in turn_records:  # one pass by origin (R2-10)
        is_user = json.loads(record["metadata_json"])["origin"] == "user"
        (by_user if is_user else by_agent).append(record)
    return by_user, by_agent


def apply_turn_records(
    memory_engine: UserMemoryEngine, tenant_id: str, user_id: str, records: list
) -> None:
    """HERA-019-SUB-2 post-execution memory evolution: reconciles the
    records, then refreshes the derived topic tracks and profile so the
    NEXT turn's build_memory_context call sees them. Runs inside the same
    asyncio.to_thread offload the pipeline's turn already uses."""
    if not records:
        return
    memory_engine.reconcile_records(tenant_id, user_id, records)
    memory_engine.update_topic_tracks(tenant_id, user_id)
    memory_engine.refresh_user_profile(tenant_id, user_id)
