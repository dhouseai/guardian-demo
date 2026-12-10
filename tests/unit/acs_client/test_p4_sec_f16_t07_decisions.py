# component: p4_security_test_suite
# role: acs_f16_t07_decision_application_tests
# consumes: guardian/shared/acs_client (decisions, channel), guardian/acs_guardian
# produces: pytest_results
# db_role: none (tmp stores only)

"""F16-T07: the client applies every disposition as §6.4 requires (C-25,
C-26, C-28, C-42) under AD-6 (no approver; DEFER bounded by the turn budget,
failing closed at its deadline): ALLOW proceeds unchanged, DENY blocks, MODIFY
proceeds modified (§6.3), ASK is refused, DEFER waits at most its resolution
time or the turn's remaining budget and then denies."""

import time

import pytest

from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.budget import TurnBudget
from guardian.shared.acs_client.classes import classify
from guardian.shared.acs_client.decisions import (
    Decision,
    InvalidModifications,
    apply_decision,
    apply_modifications,
)
from guardian.shared.acs_client.errors import GuardDenied
from tests.unit.acs_client.acs_support import Override, make_guardian, opened

PAYLOAD = {"tool": {"name": "text_search"}, "arguments": {
    "query": {"value": "q", "provenance": {"provenance_id": "pv-1", "origin": "user_input"}}}}


def _apply(decision, payload=PAYLOAD, *, method="steps/toolCallRequest", budget_ms=10_000):
    return apply_decision(decision, payload, method=method, budget=TurnBudget(budget_ms, 2_000),
                          cancel=None)


def _defer(timeout_ms, timeout_decision="deny"):
    return Decision("defer", "r", "c", defer_details={
        "reason": "pending_dependency", "resolution_method": "human_approval",
        "resolution_timeout_ms": timeout_ms, "timeout_decision": timeout_decision})


def test_allow_proceeds_unchanged_and_deny_blocks():
    assert _apply(Decision("allow", "r", "c")) is PAYLOAD
    with pytest.raises(GuardDenied, match="denied"):
        _apply(Decision("deny", "r", "c"))


def test_an_ask_is_refused_by_a_client_with_no_approver(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    Override(guardian, "steps/userMessage", "ask", extra={"ask_details": {
        "approver": {"type": "human", "id": "nobody"}, "question": "?", "timeout_seconds": 1}})
    payload = payloads.user_message("q", factory.new("user_input", "hera:query"))
    decision = channel.step(classify("user.message"), payload, turn_id=turn)
    assert decision.decision == "ask"
    with pytest.raises(GuardDenied, match="ask_without_approver"):
        _apply(decision, payload, method="steps/userMessage")


@pytest.mark.parametrize("timeout_decision", ["deny", "ask"])
def test_an_expired_defer_denies(timeout_decision):
    with pytest.raises(GuardDenied, match="defer_expired"):
        _apply(_defer(0, timeout_decision))


def test_a_defer_waits_its_resolution_time_then_denies():
    started = time.monotonic()
    with pytest.raises(GuardDenied, match="defer_expired"):
        _apply(_defer(300))
    assert 0.25 < time.monotonic() - started < 2


def test_a_defer_never_outlasts_the_turn_budget():
    budget = TurnBudget(200, 2_000)
    started = time.monotonic()
    with pytest.raises(GuardDenied, match="defer_expired"):
        apply_decision(_defer(10_000), PAYLOAD, method="steps/memoryStore", budget=budget,
                       cancel=None)
    assert time.monotonic() - started < 1.5 and budget.remaining_s() == 0


def test_a_defer_from_the_guardian_ends_in_a_denial(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    Override(guardian, "steps/userMessage", "defer", extra={"defer_details": {
        "reason": "low_confidence", "resolution_method": "timeout",
        "resolution_timeout_ms": 50}})
    payload = payloads.user_message("q", factory.new("user_input", "hera:query"))
    decision = channel.step(classify("user.message"), payload, turn_id=turn)
    assert decision.decision == "defer"
    with pytest.raises(GuardDenied, match="defer_expired"):
        _apply(decision, payload, method="steps/userMessage")


def test_a_valid_modify_is_applied_exactly():
    redacted = _apply(Decision("modify", "r", "c", modifications={
        "redactions": [{"path": "/tool/name", "replacement": "text_search"}],
        "parameter_overrides": {"query": "safer query"}}))
    assert redacted["arguments"]["query"]["value"] == "safer query"
    assert redacted["arguments"]["query"]["provenance"] == PAYLOAD["arguments"]["query"][
        "provenance"]
    assert PAYLOAD["arguments"]["query"]["value"] == "q"  # the original is untouched


# Every target exists and applies alone, and applied in order the pair would
# succeed, so only the §6.3 disjointness check can refuse it.
@pytest.mark.parametrize("paths, overrides", [
    (["/arguments/query/value"], {"query": "safer query"}),  # equal to an override target
    (["/tool/name", "/tool"], {}),  # a descendant, then its ancestor (no provenance in it)
    (["/tool/name", "/tool/name"], {}),  # two equal redactions
])
def test_overlapping_existing_targets_are_a_deny(paths, overrides):
    method = "steps/toolCallRequest"
    for path in paths:
        apply_modifications({"redactions": [{"path": path}]}, PAYLOAD, method=method)
    apply_modifications({"parameter_overrides": overrides}, PAYLOAD, method=method)
    modifications = {"redactions": [{"path": path} for path in paths],
                     "parameter_overrides": overrides}
    with pytest.raises(InvalidModifications, match="not disjoint"):
        apply_modifications(modifications, PAYLOAD, method=method)
    with pytest.raises(GuardDenied, match="invalid_modifications"):
        _apply(Decision("modify", "r", "c", modifications=modifications))


def test_an_unknown_disposition_is_a_denial():
    with pytest.raises(GuardDenied):
        _apply(Decision("proceed", "r", "c"))
