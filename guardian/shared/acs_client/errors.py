# component: shared_acs_client
# role: acs_client_refusal_types
# consumes: guardian/shared/points/step_gate.py
# produces: GuardDenied, GuardUnavailable, GuardConfigError
# db_role: none

"""How a guarded step that may not proceed reaches HERA's callers.

- `GuardDenied` (a PermissionError, so the SSE route answers 403 before any
  frame): the Guardian decided DENY, a DEFER expired, an ASK came to a
  client with no approver, or a MODIFY couldn't be applied (C-28: treated
  as DENY). The step didn't run.
- `GuardUnavailable` (503): no usable decision: the Guardian unreachable,
  slow past the budget, malformed, unverifiable, an error instead of a
  decision, a refused or invalid handshake, a misconfigured client. Under
  `on_decision_failure: deny` and startup `refuse` the step didn't run.
- `GuardConfigError` is the client's own configuration fault (a kind of
  GuardUnavailable: no guarded turn can start).

Each subclasses the step-gate point's core outcome (S1-03b E-1; S2-04a):
StepGateDenied, StepGateUnavailable and, for GuardConfigError, also
StepGateConfigError. The messages stay the gateway's own (the core's
`message` keyword), and pickling keeps type, reason, method and message.

`reason` is a fixed internal code (never request content, keys or the
Guardian's raw text); the message the route shows is generic."""

from guardian.shared.points.step_gate import (
    StepGateConfigError,
    StepGateDenied,
    StepGateUnavailable,
)


class GuardDenied(StepGateDenied):
    def __init__(self, reason: str, *, method: str = ""):
        super().__init__(reason, method=method, message=f"denied by the ACS Guardian ({reason})")


class GuardUnavailable(StepGateUnavailable):
    def __init__(self, reason: str, *, method: str = ""):
        super().__init__(
            reason, method=method, message=f"no usable ACS Guardian decision ({reason})"
        )


class GuardConfigError(GuardUnavailable, StepGateConfigError):
    pass
