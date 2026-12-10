# component: p4_security_test_suite
# role: s2_04a_review_fixes_tests
# consumes: guardian/shared/acs_client (guard, guard_steps, step_gate_plugin, payloads, errors),
#           guardian/shared/points/step_gate.py,
#           tests/unit/acs_client/test_s2_04a_step_gate_plugin.py
# produces: pytest_results
# db_role: none (tmp Guardian stores only)

"""S2-04a code review, findings 1, 2 and 7.

1. A failed finish aborts the turn itself, and only a turn's first abort
   sends anything, so a caller that goes on past a refused turnEnd still
   leaves its Guardian session ended; a caller's misuse (an unknown write)
   is no "no usable decision": its session is ended too.
2. After a plug-in step's internal error, a finish (the core's, or
   open_turn's on a clean exit) raises that error again, not G-5's
   step_after_turn_end.
7. The plug-in names writes from the core's HOP_WRITES, not its own copy."""

import logging

import pytest

from guardian.shared.acs_client import guard as guard_module
from guardian.shared.acs_client import guard_steps, payloads
from guardian.shared.acs_client.errors import GuardConfigError, GuardDenied, GuardUnavailable
from guardian.shared.acs_client.step_gate_plugin import plugin
from guardian.shared.points import step_gate
from guardian.shared.points.step_gate import WriteDescriptor
from tests.unit.acs_client import test_s2_04a_step_gate_plugin as s2_04a
from tests.unit.acs_client.acs_support import Override, serve
from tests.unit.acs_client.test_s2_04a_step_gate_plugin import (
    _assert_internal,
    _boom,
    _identity,
    _Recording,
    _sessions,
)

guarded, sent = s2_04a.guarded, s2_04a.sent  # the S2-04a fixtures


def _open(open_turn):
    return open_turn(**_identity(True), permitted_tools=("text_search",), worker=False)


@pytest.mark.parametrize(
    "open_turn", [guard_module.guarded_turn, plugin.open_turn], ids=["guarded_turn", "plugin"]
)
def test_a_caller_past_a_refused_turn_end_still_ends_its_session(guarded, sent, open_turn):
    guardian, env = guarded
    Override(guardian, "steps/turnEnd", "deny", nth=1)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardConfigError, match="step_after_turn_end"):
            with _open(open_turn) as handle:
                handle.user_message("q?")
                with pytest.raises(GuardDenied):
                    handle.finish()  # the core catches the 403 and goes on
                ended = list(sent)
    assert ended[-2:] == ["turn.end", "session.end"]  # the abort's, sent once
    assert sent == ended  # nothing more on the way out
    assert [status for _, status in _sessions(guardian, "t")] == ["sealed"]


def test_a_failed_finish_with_no_usable_decision_sends_nothing_more(guarded, sent):
    guardian, env = guarded
    Override(guardian, "steps/turnEnd", "deny", raise_error=RuntimeError("synthetic"))
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardConfigError, match="step_after_turn_end"):
            with _open(guard_module.guarded_turn) as guard:
                with pytest.raises(GuardUnavailable):
                    guard.finish()
                before = len(sent)
    assert len(sent) == before and sent[-1] == "turn.end"


def test_an_unknown_write_still_ends_the_session(guarded):
    guardian, env = guarded
    unknown = WriteDescriptor(
        "trajectory.append", "atdp_trajectory", "user", 0, "text_search", 0, "search"
    )  # the wrong scope
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardConfigError, match="write_descriptor_unknown"):
            with _open(guard_module.guarded_turn) as guard:
                guard.search(guard.user_message("q?"), lambda _q: [])
                guard.authorize_writes([unknown])
    assert [status for _, status in _sessions(guardian, "t")] == ["sealed"]


@pytest.mark.parametrize("finish", [False, True], ids=["clean_exit", "core_finish"])
def test_a_finish_after_an_internal_error_reports_that_error(
    guarded, sent, monkeypatch, caplog, finish
):
    guardian, env = guarded
    monkeypatch.setattr(payloads, "user_message", _boom)
    caplog.set_level(logging.DEBUG)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardUnavailable) as caught:
            with _open(plugin.open_turn) as handle:
                with pytest.raises(GuardUnavailable):
                    handle.user_message("q?")  # the core catches it and goes on
                aborted = len(sent)
                if finish:
                    handle.finish()
    _assert_internal(caught, "user_message", caplog)
    assert len(sent) == aborted  # aborted once, by the step
    assert [status for _, status in _sessions(guardian, "t")] == ["sealed"]


def test_the_plugin_names_writes_from_the_cores_table():
    assert guard_steps.HOP_WRITES is step_gate.HOP_WRITES


def test_the_plugin_follows_a_change_to_the_cores_table(monkeypatch):
    """A drifted core row is named; the row it replaced is refused (review #7)."""
    drifted = WriteDescriptor(
        "trajectory.append", "atdp_trajectory", "user", 0, "text_search", 2, "search"
    )
    row = (drifted.operation, drifted.store, drifted.scope)
    monkeypatch.setattr(guard_steps, "HOP_WRITES", (row, step_gate.HOP_WRITES[1]))
    steps = _Recording(True, 2)
    assert steps._named(drifted).scope == "user"
    with pytest.raises(GuardConfigError, match="write_descriptor_unknown"):
        steps._named(step_gate.turn_writes([{}, {}], None)[0])
