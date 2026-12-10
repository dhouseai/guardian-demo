# component: shared_acs_client
# role: acs_client_decision_application
# consumes: guardian/shared/acs_client (budget, errors), guardian/shared/request_cancel.py
# produces: Decision, apply_decision, apply_modifications, InvalidModifications
# db_role: none

"""Applying a verified decision to the step's payload (F16-T07; C-25, C-26,
C-28, C-42; pinned §6, §6.3, §6.4, §9.2; AD-6 as settled: no approver UI,
DEFER bounded by the turn budget, failing closed at its deadline).

- **ALLOW**: the payload as sent.
- **DENY**: GuardDenied; the step doesn't run.
- **MODIFY**: the step runs on the modified payload, which the caller reads
  its values back from. §6.3 checked first; a MODIFY that breaks it, or that
  HERA can't apply, is a DENY (C-28: "MUST fail closed, treating the
  decision as DENY"; audited, S-04):
  - `modified_content` (wholesale replacement of the payload by a string)
    has nothing to replace in HERA's structured payloads: not applicable;
  - each `redactions[].path` is an RFC 6901 pointer to an existing member,
    never into a Provenance object and never onto a member holding one
    (lineage is code-populated, §7; replacing `/results/0` would drop its
    provenance); `replacement` defaults to "[REDACTED]";
  - `parameter_overrides` only on toolCallRequest, only for existing
    arguments other than `resource`, each replacing `arguments/<name>/value`;
  - every target disjoint from every other: none equal to, an ancestor of
    or a descendant of another (§6.3; for redactions among themselves too,
    so the result is order-free);
  - the caller may also refuse (a step whose MODIFY it can't map back to its
    action, e.g. a trajectory write: `modify_not_applicable`).
- **ASK**: HERA's client can't route an approval (§9.2; the Guardian must
  substitute). One arriving anyway is a DENY (`ask_without_approver`).
- **DEFER**: the step is suspended until `resolution_timeout_ms` or the
  turn's remaining budget, whichever is first, then `timeout_decision`
  applies: `deny` (the default), and `ask` is a deny too. v0.1 has no way
  to deliver a resolution (no notifications, §3), so the wait always ends in
  that denial; it is cancellable with the turn (FC14). Cascading deferrals
  are bounded on the Guardian (§6) and by this budget."""

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from guardian.shared.acs_client.budget import TurnBudget
from guardian.shared.acs_client.errors import GuardDenied
from guardian.shared.request_cancel import CancelToken, RequestCancelled

_PROVENANCE = frozenset({"provenance", "registration_provenance", "parser_provenance"})


class InvalidModifications(Exception):
    pass


@dataclass(frozen=True)
class Decision:
    decision: str
    request_id: str
    chain_hash: Optional[str]
    reason_codes: tuple = ()
    modifications: Optional[dict] = None
    defer_details: Optional[dict] = None
    extra: dict = field(default_factory=dict)


def _tokens(pointer) -> list:
    if type(pointer) is not str or not pointer.startswith("/"):
        raise InvalidModifications("not a JSON pointer")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def _overlaps(left: list, right: list) -> bool:
    shorter = min(len(left), len(right))
    return left[:shorter] == right[:shorter]


def _parent(document, tokens: list):
    node = document
    for token in tokens[:-1]:
        node = _child(node, token)
    if type(node) is dict and tokens[-1] in node:
        return node, tokens[-1]
    if type(node) is list and tokens[-1].isdigit() and int(tokens[-1]) < len(node):
        return node, int(tokens[-1])
    raise InvalidModifications("a target doesn't exist")


def _child(node, token):
    if type(node) is dict and token in node:
        return node[token]
    if type(node) is list and token.isdigit() and int(token) < len(node):
        return node[int(token)]
    raise InvalidModifications("a target doesn't exist")


def _holds_provenance(node) -> bool:
    if type(node) is dict:
        return any(key in _PROVENANCE or _holds_provenance(value) for key, value in node.items())
    return type(node) is list and any(_holds_provenance(item) for item in node)


def apply_modifications(modifications: dict, payload: dict, *, method: str) -> dict:
    if "modified_content" in modifications:
        raise InvalidModifications("wholesale replacement is not applicable to these payloads")
    targets = []
    for redaction in modifications.get("redactions", ()):
        targets.append((_tokens(redaction["path"]), redaction.get("replacement", "[REDACTED]")))
    overrides = modifications.get("parameter_overrides", {})
    if overrides and method != "steps/toolCallRequest":
        raise InvalidModifications("parameter_overrides apply to tool calls only")
    for name, value in overrides.items():
        if name == "resource" or name not in payload.get("arguments", {}):
            raise InvalidModifications("an override names no overridable argument")
        targets.append((["arguments", name, "value"], value))
    for index, (tokens, _) in enumerate(targets):
        if any(token in _PROVENANCE for token in tokens) or tokens == [""]:
            raise InvalidModifications("a target is provenance or the whole payload")
        container, key = _parent(payload, tokens)
        if _holds_provenance(container[key]):
            raise InvalidModifications("a target holds provenance")
        if any(_overlaps(tokens, other) for other, _ in targets[index + 1:]):
            raise InvalidModifications("targets are not disjoint")
    result = copy.deepcopy(payload)
    for tokens, value in targets:
        container, key = _parent(result, tokens)
        container[key] = value
    return result


def _wait_defer(details: dict, budget: TurnBudget, cancel: Optional[CancelToken]) -> None:
    wait_s = min(details["resolution_timeout_ms"] / 1000.0, budget.remaining_s())
    if wait_s <= 0:
        return
    woken = threading.Event()
    unregister = cancel.on_cancel(woken.set) if cancel is not None else (lambda: None)
    started = time.perf_counter()
    try:
        woken.wait(wait_s)
    finally:
        unregister()
        budget.consume(time.perf_counter() - started)
    if cancel is not None and cancel.cancelled:
        raise RequestCancelled("the turn was abandoned during a deferred decision")


def apply_decision(decision: Decision, payload: dict, *, method: str, budget: TurnBudget,
                   cancel: Optional[CancelToken]) -> dict:
    if decision.decision == "allow":
        return payload
    if decision.decision == "modify":
        try:
            return apply_modifications(decision.modifications, payload, method=method)
        except InvalidModifications:
            raise GuardDenied("invalid_modifications", method=method) from None
    if decision.decision == "ask":
        raise GuardDenied("ask_without_approver", method=method)
    if decision.decision == "defer":
        _wait_defer(decision.defer_details, budget, cancel)
        raise GuardDenied("defer_expired", method=method)
    raise GuardDenied("denied", method=method)
