# component: shared_acs_client
# role: acs_client_turn_budget
# consumes: none
# produces: TurnBudget
# db_role: none

"""The turn's cumulative Guardian budget (the user's brief: "bound each
request and enforce an absolute cumulative turn deadline; each request uses
only the remaining turn budget").

Every Guardian round trip and every DEFER wait in one HERA turn draws on one
budget, `turn_budget_ms`: the time spent waiting for decisions, summed. A
request's timeout is the smallest of the ServerHello's
`timeout_config.default_ms` (§4), the client's own per-request cap and what
the turn has left. Once nothing is left, no further step can get a decision,
so it fails closed (`budget_exhausted`). Work outside the Guardian (the
model's generation, disk writes) doesn't draw on it: those have their own
bounds (P4-1, P4-S3), and a turn's Guardian time stays bounded however slow
generation is. Measured with `time.perf_counter` (monotonic and high-resolution;
`time.monotonic` ticks in about 15.6 ms steps on Windows, which would charge a
fast round trip as nothing)."""

import threading
import time


class TurnBudget:
    def __init__(self, total_ms: int, request_cap_ms: int):
        self._remaining = total_ms / 1000.0
        self._cap = request_cap_ms / 1000.0
        self._lock = threading.Lock()

    def remaining_s(self) -> float:
        with self._lock:
            return max(self._remaining, 0.0)

    def request_timeout_s(self, server_default_ms: int | None = None) -> float:
        return min(self.close_timeout_s(server_default_ms), self.remaining_s())

    def close_timeout_s(self, server_default_ms: int | None = None) -> float:
        """One request's cap, whatever the turn has left: for the close-out of
        a turn whose client has gone (nothing waits on the answer)."""
        return self._cap if server_default_ms is None else min(self._cap,
                                                                server_default_ms / 1000.0)

    def consume(self, seconds: float) -> None:
        with self._lock:
            self._remaining -= max(seconds, 0.0)

    def timed(self):
        """A context manager that charges the elapsed time to the budget."""
        return _Charge(self)


class _Charge:
    def __init__(self, budget: TurnBudget):
        self._budget = budget

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._budget.consume(time.perf_counter() - self._start)
        return False
