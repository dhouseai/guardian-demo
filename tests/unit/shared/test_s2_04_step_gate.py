# component: tier_split_test_suite
# role: s2_04_step_gate_point
# consumes: guardian/shared/points/step_gate.py, guardian/shared/points/step_gate_default.py,
#           guardian/shared/plugins/startup.py, guardian/shared/request_cancel.py
# produces: pytest_results
# db_role: none

"""S2-04: the step-gate point's core half (roadmap S2-04; S1-03b R-0.2 to
R-0.4, §7.1, E-3, E-4, AC-16's reason-code half, G-4, G-5, G-7, G-10, G-13,
G-14, G-17, RP-8, H-4; CT-31, CT-52, CT-53). Plug-ins are fake distributions
written to a fresh tmp_path directory per discovery (S2-02 handover rule
30); the effective tier is injected (CT-49). The gateway's plug-in is
S2-04a's."""

import itertools
import logging
from pathlib import Path

import pytest

from guardian.shared.plugins.compatibility import CompatibilityReason, check_compatibility
from guardian.shared.plugins.declaration import PluginDeclaration, PluginPoint, Tier
from guardian.shared.plugins.health import HealthResult
from guardian.shared.plugins.registry import RegistryReason, discover
from guardian.shared.plugins.startup import (
    CORE_POINT_SPECS,
    PluginStartRefused,
    StartOutcome,
    make_startup_hook,
    run_startup_checks,
)
from guardian.shared.points.step_gate import (
    STEP_GATE_SPEC,
    StepGate,
    StepGateConfigError,
    StepGateDenied,
    StepGateUnavailable,
    TurnHandle,
    WriteDescriptor,
    turn_writes,
)
from guardian.shared.points.step_gate_default import LogOnlyStepGate, LogOnlyTurn
from guardian.shared.request_cancel import CancelToken, RequestCancelled

REPO = Path(__file__).resolve().parents[3]
SECRET = "s2-04-planted-secret-7Q"
PAID = frozenset({Tier.PROFESSIONAL, Tier.ENTERPRISE})
TURN_FACTS = dict(
    tenant_id="t1",
    user_id="u1",
    hera_session_id="s1",
    authenticated=True,
    permitted_tools=("text_search",),
    worker=True,
)
_ids = itertools.count()


class Effect:
    """An effect callable that counts its calls and returns a fixed value."""

    def __init__(self, value):
        self.value, self.calls = value, []

    def __call__(self, *args):
        self.calls.append(args)
        return self.value


def _declaration(**changes) -> PluginDeclaration:
    fields = dict(
        point=PluginPoint.STEP_GATE,
        plugin_id="fake",
        api_version=1,
        tiers=PAID,
        capabilities=frozenset({"turn", "replay"}),
    )
    return PluginDeclaration(**{**fields, **changes})


# The core refusal exceptions (§7.1, E-3, E-4; AC-16's reason-code half).


def test_exception_types():
    assert issubclass(StepGateDenied, PermissionError)
    assert issubclass(StepGateUnavailable, Exception)
    assert not issubclass(StepGateUnavailable, PermissionError)
    assert issubclass(StepGateConfigError, StepGateUnavailable)
    assert not issubclass(StepGateConfigError, PermissionError)
    assert not issubclass(StepGateDenied, StepGateUnavailable)
    assert not issubclass(StepGateUnavailable, StepGateDenied)


@pytest.mark.parametrize(
    "kind,text",
    [
        (StepGateDenied, "step denied by the step gate (keyring_unusable)"),
        (StepGateUnavailable, "no usable step-gate decision (keyring_unusable)"),
        (StepGateConfigError, "no usable step-gate decision (keyring_unusable)"),
    ],
)
def test_exception_reason_method_and_fixed_message(kind, text):
    exc = kind("keyring_unusable", method=f"steps/{SECRET}")
    assert exc.reason == "keyring_unusable"
    assert exc.method == f"steps/{SECRET}"
    assert str(exc) == text
    assert SECRET not in str(exc) and SECRET not in repr(exc.args)
    assert kind("guardian_url_missing").method == ""


@pytest.mark.parametrize("kind", [StepGateDenied, StepGateUnavailable, StepGateConfigError])
def test_a_subclass_keeps_its_own_message(kind):
    """E-1 for S2-04a: a plug-in's subclass passes its fixed message through,
    so it isn't wrapped in the core's."""

    class PluginRefusal(kind):
        def __init__(self, reason: str, *, method: str = ""):
            super().__init__(reason, method=method, message=f"plug-in refusal ({reason})")

    exc = PluginRefusal("keyring_unusable", method="steps/userMessage")
    assert str(exc) == "plug-in refusal (keyring_unusable)"
    assert (exc.reason, exc.method) == ("keyring_unusable", "steps/userMessage")
    assert isinstance(exc, kind)


# The spec (R-0.2 to R-0.4) and CORE_POINT_SPECS.


def test_spec_fields():
    spec = STEP_GATE_SPEC
    assert spec.point is PluginPoint.STEP_GATE
    assert spec.interface is StepGate
    assert spec.current_api_version == 1
    assert spec.supported_api_versions == frozenset({1})
    assert spec.mandatory_capabilities == frozenset({"turn", "replay"})
    assert spec.optional_capabilities == frozenset()
    assert spec.permitted_tiers == PAID


def test_core_point_specs_holds_the_step_gate_once():
    assert [s for s in CORE_POINT_SPECS if s.point is PluginPoint.STEP_GATE] == [STEP_GATE_SPEC]
    assert len({s.point for s in CORE_POINT_SPECS}) == len(CORE_POINT_SPECS)


@pytest.mark.parametrize("tier", sorted(PAID))
def test_a_conforming_declaration_is_compatible(tier):
    result = check_compatibility(STEP_GATE_SPEC, tier, _declaration())
    assert result.compatible
    assert result.available_capabilities == frozenset({"turn", "replay"})


def test_missing_replay_is_incompatible():
    result = check_compatibility(
        STEP_GATE_SPEC, Tier.PROFESSIONAL, _declaration(capabilities=frozenset({"turn"}))
    )
    assert result.reasons == (CompatibilityReason.CAPABILITY_REQUIRED_MISSING,)
    assert result.missing_capabilities == frozenset({"replay"})


def test_community_is_wrong_tier_whatever_is_declared():
    result = check_compatibility(
        STEP_GATE_SPEC, Tier.COMMUNITY, _declaration(tiers=frozenset(Tier))
    )
    assert result.reasons == (CompatibilityReason.WRONG_TIER,)


def test_version_two_is_unsupported():
    result = check_compatibility(STEP_GATE_SPEC, Tier.ENTERPRISE, _declaration(api_version=2))
    assert result.reasons == (CompatibilityReason.API_VERSION_UNSUPPORTED,)


# The log-only default: Protocols, steps and values (G-7, G-10, G-13).


def test_default_satisfies_the_protocols():
    gate = LogOnlyStepGate()
    assert isinstance(gate, StepGate)
    with gate.open_turn(**TURN_FACTS) as turn:
        assert isinstance(turn, TurnHandle)
    assert isinstance(LogOnlyTurn(), TurnHandle)


def test_a_full_turn_allows_every_step_and_returns_values_unchanged():
    query, results, answer, engine = "q", [{"title": "a"}], object(), object()
    by_user, by_agent = [{"r": 1}], [{"r": 2}]
    read, search, model = Effect((engine, "memory")), Effect(results), Effect(answer)
    with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
        assert (turn.query, turn.memory_context, turn.worker_query) == (None, "", None)
        assert turn.user_message(query) is query
        assert turn.read_memory(read) == (engine, "memory")
        assert turn.memory_context == "memory"
        assert turn.search(query, search) is results
        assert turn.query is query
        assert turn.worker(query, results, model) is answer
        assert turn.worker_query is query
        delivered, delivered_answer = turn.respond(results, answer)
        assert delivered is results and delivered_answer is answer
        assert turn.memory_context == "memory"
        assert turn.authorize_writes(turn_writes(results, answer)) is None
        assert turn.memory_records(by_user, by_agent) == by_user + by_agent
        assert turn.finish() is None
    assert read.calls == [()] and search.calls == [(query,)] and model.calls == [(query,)]


def test_memory_records_with_empty_groups():
    with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
        assert turn.memory_records([], []) == []
        assert turn.memory_records([], [{"r": 2}]) == [{"r": 2}]


def test_an_effect_exception_propagates_unchanged():
    boom = RuntimeError("effect failed")

    def run(_query):
        raise boom

    with pytest.raises(RuntimeError) as caught:
        with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
            turn.search("q", run)
    assert caught.value is boom


# G-4: scope.


def test_a_clean_exit_finishes_the_turn():
    with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
        turn.user_message("q")
    with pytest.raises(StepGateConfigError):
        turn.user_message("q")


def test_an_exception_in_the_block_is_reraised_unchanged_and_aborts():
    boom = ValueError("caller failed")
    with pytest.raises(ValueError) as caught:
        with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
            raise boom
    assert caught.value is boom
    with pytest.raises(StepGateConfigError):
        turn.finish()


def test_a_denial_inside_the_block_is_not_changed():
    with pytest.raises(StepGateDenied) as caught:
        with LogOnlyStepGate().open_turn(**TURN_FACTS):
            raise StepGateDenied("policy")
    assert caught.value.reason == "policy"


def test_finish_is_idempotent():
    with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
        turn.finish()
        turn.finish()


# G-5: a step after finish or abort is a configuration error; no effect runs.


def _steps(effect):
    return {
        "user_message": lambda t: t.user_message("q"),
        "read_memory": lambda t: t.read_memory(effect),
        "search": lambda t: t.search("q", effect),
        "worker": lambda t: t.worker("q", [], effect),
        "respond": lambda t: t.respond([], None),
        "authorize_writes": lambda t: t.authorize_writes(()),
        "memory_records": lambda t: t.memory_records([], []),
    }


def _ended(how: str) -> LogOnlyTurn:
    if how == "finished":
        with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
            turn.finish()
        return turn
    with pytest.raises(KeyError):
        with LogOnlyStepGate().open_turn(**TURN_FACTS) as turn:
            raise KeyError("x")
    return turn


@pytest.mark.parametrize("how", ["finished", "aborted"])
@pytest.mark.parametrize("step", list(_steps(None)))
def test_a_step_after_the_turn_ended_raises_config_error(how, step):
    effect = Effect((None, ""))
    turn = _ended(how)
    with pytest.raises(StepGateConfigError) as caught:
        _steps(effect)[step](turn)
    assert caught.value.reason == "step_after_turn_end"
    assert caught.value.method == step
    assert effect.calls == []


def test_finish_after_abort_raises():
    with pytest.raises(StepGateConfigError):
        _ended("aborted").finish()


# G-17: a cancelled turn's steps raise the cancellation; no effect runs.


@pytest.mark.parametrize("step", [*_steps(None), "finish"])
def test_a_cancelled_turn_raises_at_each_step_and_aborts(step):
    effect, cancel = Effect((None, "")), CancelToken()
    steps = {**_steps(effect), "finish": lambda t: t.finish()}
    with pytest.raises(RequestCancelled):
        with LogOnlyStepGate().open_turn(**TURN_FACTS, cancel=cancel) as turn:
            cancel.cancel()
            steps[step](turn)
    assert effect.calls == []
    with pytest.raises(StepGateConfigError):
        turn.user_message("q")


@pytest.mark.parametrize("step", ["read_memory", "search", "worker"])
def test_a_cancel_during_the_effect_raises_before_the_value_is_used(step):
    cancel = CancelToken()

    def effect(*_args):
        cancel.cancel()  # the client left while the effect ran
        return (None, "memory") if step == "read_memory" else ["value"]

    calls = {
        "read_memory": lambda t: t.read_memory(effect),
        "search": lambda t: t.search("q", effect),
        "worker": lambda t: t.worker("q", [], effect),
    }
    with pytest.raises(RequestCancelled):
        with LogOnlyStepGate().open_turn(**TURN_FACTS, cancel=cancel) as turn:
            calls[step](turn)
    assert turn.memory_context == ""


def test_a_cancelled_turn_with_no_step_left_is_cancelled_at_the_implicit_finish():
    cancel = CancelToken()
    with pytest.raises(RequestCancelled):
        with LogOnlyStepGate().open_turn(**TURN_FACTS, cancel=cancel):
            cancel.cancel()


def test_a_committed_turn_runs_its_steps():
    cancel = CancelToken()
    with LogOnlyStepGate().open_turn(**TURN_FACTS, cancel=cancel) as turn:
        assert turn.user_message("q") == "q"
        cancel.commit()
        cancel.cancel()  # too late: the turn committed
        assert turn.memory_records([1], [2]) == [1, 2]
        turn.finish()


# G-13: nothing of a step's content is logged.


def test_no_step_content_is_logged(caplog):
    caplog.set_level(logging.DEBUG)
    planted = f"content-{SECRET}"
    results = [{"title": planted, "text": planted}]
    gate = LogOnlyStepGate()
    with gate.open_turn(
        **{**TURN_FACTS, "tenant_id": planted, "user_id": planted, "hera_session_id": planted}
    ) as turn:
        turn.user_message(planted)
        turn.read_memory(Effect((None, planted)))
        turn.search(planted, Effect(results))
        turn.worker(planted, results, Effect(planted))
        turn.respond(results, planted)
        turn.authorize_writes(turn_writes(results, planted))
        turn.memory_records([{"m": planted}], [{"m": planted}])
    gate.replay(
        tenant_id=planted,
        user_id=planted,
        hera_session_id=planted,
        cursor=planted,
        read=Effect(results),
    )
    with pytest.raises(StepGateConfigError):
        turn.search(planted, Effect(results))
    messages = [
        r.getMessage() for r in caplog.records if r.name.startswith("guardian.shared.points")
    ]
    assert any("search allowed" in m for m in messages)
    assert any("refused" in m for m in messages)
    assert all(SECRET not in m for m in messages)
    assert SECRET not in caplog.text


# RP-8 and H-4.


def test_replay_calls_read_once_and_returns_its_result():
    steps = [{"step_id": "2"}]
    read = Effect(steps)
    assert (
        LogOnlyStepGate().replay(
            tenant_id="t", user_id="u", hera_session_id="s", cursor="c-1", read=read
        )
        is steps
    )
    assert read.calls == [("c-1",)]


@pytest.mark.parametrize("empty", [[], None])
def test_an_empty_replay_is_an_empty_list(empty):
    read = Effect(empty)
    assert (
        LogOnlyStepGate().replay(
            tenant_id="t", user_id="u", hera_session_id="s", cursor="c", read=read
        )
        == []
    )
    assert len(read.calls) == 1


def test_default_health_is_healthy():
    assert LogOnlyStepGate().health() == HealthResult(True)


# G-14: the core descriptors give today's writes (guard_steps.py:212-233: two per
# hop, the trajectory then the data-proxy record), apart from names and lineage.
# The comparison against writes_for itself is S2-04a's, in the gateway's tests.


def _expected(n: int, has_answer: bool) -> list[tuple]:
    hops = [(0, "text_search", "search")] + ([(1, "summarize", "worker")] if has_answer else [])
    return [
        (operation, store, scope, hop, tool, n, step)
        for hop, tool, step in hops
        for operation, store, scope in (
            ("trajectory.append", "atdp_trajectory", "session"),
            ("records.append", "data_proxy_records", "user"),
        )
    ]


@pytest.mark.parametrize("n_results", [0, 2])
@pytest.mark.parametrize("has_answer", [True, False])
def test_descriptors_give_todays_writes(n_results, has_answer):
    results = [{"title": str(i)} for i in range(n_results)]
    descriptors = turn_writes(results, object() if has_answer else None)
    assert all(isinstance(d, WriteDescriptor) for d in descriptors)
    assert [
        (d.operation, d.store, d.scope, d.hop, d.tool, d.results, d.derived_from)
        for d in descriptors
    ] == _expected(n_results, has_answer)


def test_the_core_test_imports_no_gateway_module():
    source = Path(__file__).read_text(encoding="utf-8")
    assert "from guardian.shared." + "acs_client" not in source
    assert "import guardian.shared." + "acs_client" not in source


def test_descriptors_are_frozen():
    descriptor = turn_writes([], None)[0]
    with pytest.raises(AttributeError):
        descriptor.hop = 3


# Start-up integration (S2-03, S2-03b).

GATE = """\
from contextlib import contextmanager
from guardian.shared.plugins.declaration import PluginDeclaration, PluginPoint, Tier
from guardian.shared.plugins.health import HealthResult

class Gate:
    @contextmanager
    def open_turn(self, **facts):
        yield None
    def replay(self, **facts):
        return []
    def health(self):
        return HealthResult({healthy})

plugin = Gate()
plugin.hera_plugin = PluginDeclaration(
    PluginPoint.STEP_GATE, "fake", 1, frozenset({{Tier.PROFESSIONAL, Tier.ENTERPRISE}}),
    frozenset({{"turn", "replay"}}))
"""


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def _install_gate(root: Path, healthy: str = "True") -> None:
    n = next(_ids)
    module = f"s2_04_fake_gate_{n}"
    (root / f"{module}.py").write_text(GATE.format(healthy=healthy), encoding="utf-8")
    info = root / f"hera_fake_gate_{n}-1.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: hera-fake-gate-{n}\nVersion: 1.0.0\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(
        f"[hera.plugins]\nstep_gate.fake = {module}:plugin\n", encoding="utf-8"
    )


@pytest.mark.parametrize("tier", sorted(PAID))
def test_a_healthy_gate_plugin_is_active(site, tier):
    _install_gate(site)
    report = run_startup_checks(discover([str(site)]), [STEP_GATE_SPEC], tier)
    (outcome,) = report.outcomes
    assert outcome.outcome is StartOutcome.ACTIVE
    assert outcome.plugin_ids == ("fake",)
    assert outcome.capabilities == frozenset({"turn", "replay"})


def test_no_gate_plugin_refuses_to_start(site):
    with pytest.raises(PluginStartRefused) as caught:
        run_startup_checks(discover([str(site)]), [STEP_GATE_SPEC], Tier.PROFESSIONAL)
    (outcome,) = caught.value.outcomes
    assert outcome.point is PluginPoint.STEP_GATE
    assert outcome.reason == RegistryReason.NOT_INSTALLED.value


def test_an_unhealthy_gate_plugin_refuses_to_start(site):
    _install_gate(site, healthy="False, 'keyring_unusable'")
    with pytest.raises(PluginStartRefused, match="step_gate.*unhealthy.*keyring_unusable"):
        run_startup_checks(discover([str(site)]), [STEP_GATE_SPEC], Tier.ENTERPRISE)


def test_community_needs_no_gate_plugin(site):
    report = run_startup_checks(discover([str(site)]), [STEP_GATE_SPEC], Tier.COMMUNITY)
    assert report.outcomes[0].outcome is StartOutcome.CORE_DEFAULT


def test_the_production_hook_still_runs_no_point_checks(site):
    assert make_startup_hook(path=[str(site)])() is None
    assert make_startup_hook()() is None


def test_the_default_hook_with_a_tier_checks_the_step_gate(site):
    hook = make_startup_hook(tier_provider=lambda: Tier.PROFESSIONAL, path=[str(site)])
    with pytest.raises(PluginStartRefused, match="step_gate"):
        hook()


# Boundary: the new core modules load no gateway or fleet module (S2-01).
