# component: shared_mimo_hub
# role: anonymous_turn_size_bound
# consumes: guardian/shared/atdp_logger.py, guardian/shared/data_proxy.py
# produces: turn_bound
# db_role: none

"""Q17-P (P4-SEC F10b R2-2): turn_bound, the upper bound anonymous_storage
reserves for what one anonymous turn adds to its two files (split out of
anonymous_storage to keep it under the 300-line cap)."""

import json

from guardian.shared.atdp_logger import ATDPStep
from guardian.shared.atdp_paths import ANONYMOUS_TENANT_ID
from guardian.shared.constants import L_OBS_MAX_CHARS
from guardian.shared.data_proxy import PIIRedactor

# turn_bound's allowances: the session file's own fields (a new file's
# header, step_count's digits, the separators around the new step) and the
# record's fixed fields (IDs, timestamp, report). Each is far above its use.
_SESSION_SLACK = 512
_RECORD_SLACK = 1024
_STEP_ID_BOUND = 10**12  # more digits than any real step_id
_EXTRA_INDENT = 4  # a step sits two levels deep in the session file (steps[i])


def turn_bound(session_id: str, results: list, query: str, memory_context="") -> int:
    """At least the bytes an anonymous retrieval turn adds to its two files
    (query_pipeline._guarded_hops's log_step and intercept_step arguments)."""
    observation = json.dumps(results)
    step = ATDPStep(
        observation=observation[:L_OBS_MAX_CHARS],
        hidden_state={"hop": 0},
        action={"tool": "text_search", "args": {"query": query}},
        outcome=results,
        reward=0.0,
        metadata={
            "memory_context": memory_context,
            "session_id": session_id,
            "tenant_id": ANONYMOUS_TENANT_ID,
        },
        step_id=_STEP_ID_BOUND,
    )
    text = json.dumps(step.to_dict(), indent=2)
    # Each line also gets the step's indentation in the file and, on
    # Windows, a CR (text mode).
    session = len(text) + (_EXTRA_INDENT + 1) * (text.count("\n") + 1) + _SESSION_SLACK
    redactor = PIIRedactor()
    texts = [
        redactor.redact(value)[0]
        for value in (observation, json.dumps({"hop": 0}), f"text_search({query!r})")
    ]
    record = len(json.dumps(texts + [observation])) + _RECORD_SLACK
    return session + record
