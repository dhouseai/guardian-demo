# component: p4_security_test_suite
# role: worker_output_bound_gate
# consumes: guardian/shared/query_worker_hop.py, guardian/shared/llm_response.py
# produces: pytest_results
# db_role: none

"""P4-SEC F14, AISVS C7.1.2 (the owner's check-and-bound instruction,
2026-10-21): the worker request had no output-length bound, so llama-server
would generate up to its context (32,768 tokens for the worker) on one turn.

Now every worker request carries max_tokens = WORKER_MAX_TOKENS (4,096).
It's part of the hashed request (request_sha256), not of the sampling
block, so P4-S4's V3 and the archived runs are unchanged. An answer cut at
the bound ends with finish_reason "length" and is never verified (V4).
The cases that ran the real ModelHost and a b11228 stand-in went with the
model host's server half (D-0)."""

import json

import pytest

from guardian.shared.llm_response import GENERATION_FIELDS, SAMPLING_FIELDS, completion_body
from guardian.shared.model_reservations import WORKER_RESERVATION
from guardian.shared.query_worker_hop import WORKER_MAX_TOKENS


def test_the_bound_is_above_every_observed_answer_and_inside_the_context():
    longest_observed = 2532  # P4-S3's probe, the longest generation seen
    assert longest_observed < WORKER_MAX_TOKENS < WORKER_RESERVATION.context_length // 4


def test_the_body_accepts_the_bound_and_still_refuses_any_other_field():
    body = json.loads(completion_body([], "m", {"seed": 1, "max_tokens": WORKER_MAX_TOKENS}))
    assert body["max_tokens"] == WORKER_MAX_TOKENS
    assert set(GENERATION_FIELDS) == set(SAMPLING_FIELDS) | {"max_tokens"}
    with pytest.raises(ValueError, match="n_predict"):
        completion_body([], "m", {"n_predict": 10})
