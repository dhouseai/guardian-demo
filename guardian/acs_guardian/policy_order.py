# component: acs_guardian
# role: acs_guardian_hook_order_rules
# consumes: guardian/acs_guardian/verdict.py
# produces: check_order
# db_role: none

"""Hook ordering and turn scoping (C-14, C-21; Inspect "before content").

- sessionStart is the first steps/* hook of a session, exactly once (C-14,
  hooks/session-start.json "before any other steps/* hook").
- With ACS-Inspect, agbom/snapshot comes once, after sessionStart and before
  any turn or content-bearing hook (conformance.md ACS-Inspect 1).
- A turn opens with turnStart, whose payload turn_id equals
  metadata.turn_id; every step inside it carries that metadata.turn_id
  (C-21: "required on every step between a turnStart and the matching
  turnEnd"); turnEnd closes it. One turn at a time.
- Session-level steps (sessionStart, agbom/snapshot, sessionEnd) carry no
  metadata.turn_id ("absent on session-level steps").
- sessionEnd is accepted at any point after the handshake, so a failed turn
  can still end its session (and seal its chain).
A violation is a DENY, chained like any decision: the Guardian saw it."""

from typing import Optional

from guardian.acs_guardian.verdict import Step, Verdict, deny

_SESSION_LEVEL = frozenset({"steps/sessionStart", "agbom/snapshot", "steps/sessionEnd"})


def _violation(reasoning: str) -> Verdict:
    return deny("order", "hook-order", reasoning, "hook_order_violation")


def check_order(step: Step, *, inspect: bool) -> Optional[Verdict]:
    ctx, method = step.ctx, step.method
    if method == "steps/sessionEnd":
        return _violation("sessionEnd is a session-level step") if step.turn_id else None
    if method == "steps/sessionStart":
        if ctx.started:
            return _violation("sessionStart already happened in this session")
        return _violation("sessionStart is a session-level step") if step.turn_id else None
    if not ctx.started:
        return _violation("no step may precede sessionStart")
    if method == "agbom/snapshot":
        if ctx.agbom is not None:
            return _violation("the AgBOM snapshot was already sent for this session")
        if step.turn_id or ctx.open_turn:
            return _violation("the AgBOM snapshot must precede the first turn")
        return None
    if inspect and ctx.agbom is None:
        return deny("order", "inspect-snapshot-first", "no AgBOM snapshot before content",
                    "hook_order_violation", "agbom_snapshot_missing")
    if method == "steps/turnStart":
        if ctx.open_turn is not None:
            return _violation("a turn is already open")
        if step.payload["turn_id"] != step.turn_id:
            return deny("order", "turn-id", "turnStart's turn_id must be metadata.turn_id",
                        "turn_id_mismatch")
        return None
    if ctx.open_turn is None or step.turn_id != ctx.open_turn:
        return deny("order", "turn-id", "a turn-scoped step outside its open turn",
                    "turn_id_mismatch")
    if method == "steps/turnEnd" and step.payload["turn_id"] != ctx.open_turn:
        return deny("order", "turn-id", "turnEnd names another turn", "turn_id_mismatch")
    return None
