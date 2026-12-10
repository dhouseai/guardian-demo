# component: shared_mimo_hub
# role: active_consumer_memory_classification_rules
# consumes: guardian/shared/user_workspace_pb2.py
# produces: sentence classification, record keys, _record_to_proto (for user_memory.py)
# db_role: none

"""The memory pyramid's deterministic heuristics (HERA-018), split out of
user_memory.py (D-1a): the record-type regexes, the profile and topic limits,
and the pure helpers that classify a sentence, key a record for merging and
reconciliation, and build its protobuf form. No I/O.
"""

import re
from typing import Any, Dict, List, Optional

from guardian.shared.user_workspace_pb2 import MemoryRecordProto, MemoryRecordType

_MAX_TOPIC_FILES = 20
_PROFILE_CHAR_BUDGET = 2000
_PROFILE_TYPES = ("INSTRUCTION", "PREFERENCE", "FACT")
_PROFILE_SECTION_TITLES = {
    "INSTRUCTION": "Instructions",
    "PREFERENCE": "Preferences",
    "FACT": "Facts",
}
_PRIORITY_BY_TYPE = {"INSTRUCTION": 90, "PREFERENCE": 70, "FACT": 60, "EVENT": 50}

_TYPE_TO_ENUM = {
    "FACT": MemoryRecordType.MEMORY_RECORD_TYPE_FACT,
    "EVENT": MemoryRecordType.MEMORY_RECORD_TYPE_EVENT,
    "INSTRUCTION": MemoryRecordType.MEMORY_RECORD_TYPE_INSTRUCTION,
    "PREFERENCE": MemoryRecordType.MEMORY_RECORD_TYPE_PREFERENCE,
}

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for",
    "with", "is", "am", "are", "was", "were", "i", "my", "me", "that",
    "this", "it", "be", "as", "at", "by", "have", "has", "had",
}

# Order matters: more specific/high-signal categories (INSTRUCTION,
# PREFERENCE, FACT) are checked before the looser EVENT patterns, so a
# sentence matching several categories at once is classified by its
# strongest signal rather than the last pattern that happened to match.
#
# Bare "always"/"never" are only a directive signal when they open the
# sentence (imperative mood: "Always reply in French.") — matching them
# anywhere, as an earlier version of this pattern did, also caught
# first-person statements like "I never learned to swim." or "I always
# work from home on Fridays.", misclassifying ordinary facts/preferences
# as standing instructions and surfacing them in profile.md's
# Instructions section. The explicit directive phrases (please
# always/never, from now on, remember to, ...) remain unanchored since
# they're unambiguous wherever they appear in the sentence.
_INSTRUCTION_RE = re.compile(
    r"^(always|never)\b|\b(please always|please never|from now on|"
    r"remember to|make sure to|don't forget to|do not forget to)\b",
    re.IGNORECASE,
)
_PREFERENCE_RE = re.compile(
    r"\b(i like|i love|i prefer|i hate|i dislike|my favorite|i enjoy|i can't stand)\b",
    re.IGNORECASE,
)
_FACT_RE = re.compile(
    r"\b(my name is|i am|i work at|i live in|i work as|i'm a|i use|i own)\b",
    re.IGNORECASE,
)
_EVENT_RE = re.compile(
    r"\b(yesterday|tomorrow|today|next week|last week|this weekend|"
    r"on monday|on tuesday|on wednesday|on thursday|on friday|on saturday|on sunday|"
    r"meeting|appointment|deadline|scheduled)\b",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _classify_sentence(sentence: str) -> Optional[str]:
    if _INSTRUCTION_RE.search(sentence):
        return "INSTRUCTION"
    if _PREFERENCE_RE.search(sentence):
        return "PREFERENCE"
    if _FACT_RE.search(sentence):
        return "FACT"
    if _EVENT_RE.search(sentence):
        return "EVENT"
    return None


def _normalize(content: str) -> str:
    lowered = content.lower()
    stripped = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", stripped).strip()


def _subject_key(content: str) -> str:
    words = _normalize(content).split()
    return "_".join(words[:3])


def _is_elaboration(content_a: str, content_b: str) -> bool:
    """True iff one of content_a/content_b is a word-for-word prefix of
    the other — i.e. the longer one only adds detail to the shorter one
    rather than diverging from it. Used (instead of the short 3-word
    _subject_key a candidate shares with an EXISTING persisted record)
    to decide reconcile_records's store-vs-update split: a 3-word prefix
    match alone is too coarse there, since two genuinely different facts
    that happen to open the same way — "I own a house in Texas." vs "I
    own a car in Texas." — would otherwise match on "i_own_a" and the
    second overwrite the first with no merge and no history. Requiring a
    full-word-prefix relationship still lets a same-turn elaboration
    like "I work at Acme Corp." -> "I work at Acme Corp as an engineer."
    update in place, while treating the house/car case as two distinct
    records to store separately."""
    words_a = _normalize(content_a).split()
    words_b = _normalize(content_b).split()
    if not words_a or not words_b:
        return False
    shorter, longer = (words_a, words_b) if len(words_a) <= len(words_b) else (words_b, words_a)
    return longer[: len(shorter)] == shorter


def _topic_keyword(content: str) -> str:
    words = _normalize(content).split()
    for word in words:
        if len(word) >= 4 and word not in _STOPWORDS:
            return word
    return words[0] if words else "general"


def _record_to_proto(record: Dict[str, Any]) -> MemoryRecordProto:
    return MemoryRecordProto(
        record_id=record["record_id"],
        type=_TYPE_TO_ENUM[record["type"]],
        content=record["content"],
        source_message_ids=record["source_message_ids"],
        priority_score=record["priority_score"],
        created_at_ms=record["created_at_ms"],
        updated_at_ms=record["updated_at_ms"],
        reconciliation_state=record["reconciliation_state"],
        metadata_json=record.get("metadata_json", ""),
    )
