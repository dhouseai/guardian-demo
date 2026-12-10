# component: p4_security_test_suite
# role: s2_04a_gateway_step_gate_plugin_tests
# consumes: guardian/shared/acs_client (errors, guard, guard_steps, step_gate_plugin, payloads),
#           guardian/shared/points/step_gate.py, guardian/shared/plugins,
#           guardian/query_api/sse_response.py,
#           tests/unit/acs_client/acs_support.py
# produces: pytest_results
# db_role: none (tmp Guardian stores only)

"""S2-04a: the gateway's step-gate plug-in (CT-52, CT-53, CT-54, CT-55).

The first part (writes_for's eight cases and the memoryStore payloads of
real guarded turns, as literals) was written and run green at 200fb0c,
before guard_steps.py changed; after the change, the rebuilt writes_for and
authorize_writes(turn_writes(...)) must give exactly those values (G-14,
S2-04 review A and #6). Then: E-1 and pickling; the plug-in object, its
declaration and a fresh handle (review G); AC-10 and fail-closed start-up
with the real plug-in behind a fake distribution in a fresh tmp_path; a
full turn and RP-4 against an in-process Guardian; E-2 (CT-55); G-5 in
TurnGuard (CT-54); the import boundary."""

import copy
import json
import logging
import pickle
import re
import socket
import sqlite3
from contextlib import nullcontext
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from guardian.acs_guardian.store import tenant_file_name
from guardian.query_api.sse_response import (
    GUARD_DENIED_DETAIL,
    GUARD_UNAVAILABLE_DETAIL,
    sse_response,
)
from guardian.shared.acs_client import guard as guard_module
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client import step_gate_plugin as plugin_module
from guardian.shared.acs_client.agbom import worker_component
from guardian.shared.acs_client.channel import GuardedSession
from guardian.shared.acs_client.errors import GuardConfigError, GuardDenied, GuardUnavailable
from guardian.shared.acs_client.guard_steps import TurnSteps, Write
from guardian.shared.acs_client.step_gate_plugin import INTERNAL_ERROR, plugin
from guardian.shared.plugins.compatibility import check_compatibility
from guardian.shared.plugins.declaration import PluginPoint, Tier
from guardian.shared.plugins.health import HealthResult
from guardian.shared.plugins.registry import discover
from guardian.shared.plugins.startup import (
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
from guardian.shared.request_cancel import RequestCancelled
from tests.unit.acs_client.acs_support import Override, free_port, make_guardian, serve, url
from tests.unit.acs_client.test_p4_sec_f16_t09_t11_pipeline import KEY, WEIGHTS, answer

REPO = Path(__file__).resolve().parents[3]
CODE = re.compile(r"[a-z][a-z0-9_]*")

Q, R0, R1, A = (
    {"provenance_id": "q"},
    {"provenance_id": "r0"},
    {"provenance_id": "r1"},
    {"provenance_id": "a"},
)


class _Steps(TurnSteps):
    """TurnSteps' state as a turn leaves it, with fixed provenances."""

    def __init__(self, authenticated: bool, n_results: int):
        self.authenticated = authenticated
        self.tenant_id = "t" if authenticated else "anonymous"
        self.user_id = "u" if authenticated else "anonymous"
        self.hera_session_id = "s"
        self._query_prov, self._answer_prov = Q, A
        self._result_provs = [R0, R1][:n_results]


AUTH = ("hera://tenant/t/session/s/trajectory", "hera://tenant/t/user/u/records")
ANON = ("hera://anonymous/session/s/trajectory", "hera://anonymous/records")


def _writes_expected(authenticated: bool, n: int, has_answer: bool) -> list:
    trajectory, records = AUTH if authenticated else ANON
    hops = [(0, "text_search", (R0, R1) if n else (Q,))]
    if has_answer:
        hops.append((1, "summarize", (A,)))
    return [
        Write(operation, store, scope, resource, {"hop": hop, "tool": tool, "results": n}, lineage)
        for hop, tool, lineage in hops
        for operation, store, scope, resource in (
            ("trajectory.append", "atdp_trajectory", "session", trajectory),
            ("records.append", "data_proxy_records", "user", records),
        )
    ]


CASES = [(auth, n, has) for auth in (True, False) for n in (0, 2) for has in (True, False)]


@pytest.mark.parametrize("authenticated, n_results, has_answer", CASES)
def test_writes_for_gives_todays_writes(authenticated, n_results, has_answer):
    steps = _Steps(authenticated, n_results)
    results = [{"title": str(i)} for i in range(n_results)]
    got = steps.writes_for(results, object() if has_answer else None)
    assert got == _writes_expected(authenticated, n_results, has_answer)


# The memoryStore payloads today's guarded turns send (recorded at 200fb0c):
# a worker turn with two results, then a search-only turn with none, each
# authenticated and then anonymous.


def _store(store, scope, value, pv, derived, resource, effect):
    return {
        "memory_store": {"name": store, "scope": scope},
        "operation": "create",
        "content": {
            "value": value,
            "provenance": {
                "provenance_id": pv,
                "origin": "agent_generated",
                "source_id": f"hera:{store}",
                "derived_from": derived,
            },
        },
        "metadata": {"resource": resource, "effect": effect},
    }


def _turn_stores(resources, hops, first_pv: int) -> list:
    trajectory, records = resources
    out, pv = [], first_pv
    for value, derived in hops:
        for store, scope, resource, effect in (
            ("atdp_trajectory", "session", trajectory, "trajectory.append"),
            ("data_proxy_records", "user", records, "records.append"),
        ):
            out.append(_store(store, scope, value, f"pv-{pv}", derived, resource, effect))
            pv += 1
    return out


def _hop(n, tool, results):
    return {"hop": n, "tool": tool, "results": results}


TODAYS_STORES = (
    _turn_stores(
        AUTH,
        [(_hop(0, "text_search", 2), ["pv-9", "pv-10"]), (_hop(1, "summarize", 2), ["pv-15"])],
        16,
    )
    + _turn_stores(AUTH, [(_hop(0, "text_search", 0), ["pv-7"])], 10)
    + _turn_stores(
        ANON,
        [(_hop(0, "text_search", 2), ["pv-8", "pv-9"]), (_hop(1, "summarize", 2), ["pv-14"])],
        15,
    )
    + _turn_stores(ANON, [(_hop(0, "text_search", 0), ["pv-6"])], 9)
)


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path / "guardian")

    def env(port):
        monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(port))
        monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
        monkeypatch.setenv("GUARDIAN_ACS_AUDIT_DIR", str(tmp_path / "audit"))
        # D-2d (R-37): room for a slow runner's handshake (WSL timed out at the
        # 2 s default); no test using this fixture waits for a timeout.
        monkeypatch.setenv("GUARDIAN_ACS_REQUEST_TIMEOUT_MS", "10000")
        monkeypatch.setenv("GUARDIAN_ACS_TURN_BUDGET_MS", "30000")

    monkeypatch.setattr(
        guard_module,
        "resolve_worker",
        lambda factory: worker_component(
            key=KEY,
            digest=WEIGHTS,
            context_window=8192,
            endpoint="http://127.0.0.1:8090",
            factory=factory,
        ),
    )
    return guardian, env


@pytest.fixture
def stores(monkeypatch):
    """The memoryStore payloads the client sends, in order."""
    seen = []
    real = GuardedSession.step

    def step(self, operation, payload, **kwargs):
        if "memory_store" in payload:
            seen.append(json.loads(json.dumps(payload)))
        return real(self, operation, payload, **kwargs)

    monkeypatch.setattr(GuardedSession, "step", step)
    return seen


def _identity(authenticated: bool) -> dict:
    who = "u" if authenticated else "anonymous"
    return {
        "tenant_id": "t" if authenticated else "anonymous",
        "user_id": who,
        "hera_session_id": "s",
        "authenticated": authenticated,
    }


RESULTS = [{"title": "a", "snippet": "x"}, {"title": "b", "snippet": "y"}]


def _turns(open_turn, writes) -> None:
    """Both turns per identity; open_turn is guarded_turn or plugin.open_turn,
    writes(handle, results, answer) what authorize_writes gets."""
    for authenticated in (True, False):
        with open_turn(
            **_identity(authenticated), permitted_tools=("text_search", "summarize"), worker=True
        ) as guard:
            query = guard.user_message("q?")
            results = guard.search(query, lambda _q: list(RESULTS))
            reply = guard.worker(query, results, lambda _q: answer())
            results, reply = guard.respond(results, reply)
            guard.authorize_writes(writes(guard, results, reply))
        with open_turn(
            **_identity(authenticated), permitted_tools=("text_search",), worker=False
        ) as guard:
            query = guard.user_message("q?")
            results = guard.search(query, lambda _q: [])
            results, reply = guard.respond(results, None)
            guard.authorize_writes(writes(guard, results, reply))


def test_todays_turns_send_todays_memory_store_payloads(guarded, stores):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        _turns(
            guard_module.guarded_turn,
            lambda guard, results, reply: guard.writes_for(results, reply),
        )
    assert stores == TODAYS_STORES


# G-14 after the change: the mapping gives exactly the recorded values.


class _Recording(_Steps):
    """_Steps whose requests are recorded, never sent."""

    def __init__(self, authenticated: bool, n_results: int):
        super().__init__(authenticated, n_results)
        self.state, self.sent, self._factory = "open", [], self

    def new(self, origin, source_id, derived_from=()):
        return {"origin": origin, "source_id": source_id, "derived_from": list(derived_from)}

    def _decide(self, name, payload, **kwargs):
        self.sent.append((name, payload, kwargs))
        return payload


@pytest.mark.parametrize("authenticated, n_results, has_answer", CASES)
def test_descriptors_are_named_as_todays_writes(authenticated, n_results, has_answer):
    results = [{"title": str(i)} for i in range(n_results)]
    reply = object() if has_answer else None
    expected = _writes_expected(authenticated, n_results, has_answer)
    named = _Recording(authenticated, n_results)
    assert [named._named(d) for d in turn_writes(results, reply)] == expected
    from_descriptors = _Recording(authenticated, n_results)
    from_writes = _Recording(authenticated, n_results)
    from_descriptors.authorize_writes(turn_writes(results, reply))
    from_writes.authorize_writes(expected)  # today's Write, accepted until S2-11
    assert from_descriptors.sent == from_writes.sent
    assert len(from_descriptors.sent) == len(expected)


@pytest.mark.parametrize(
    "change",
    [
        {"store": "other_store"},
        {"derived_from": "respond"},
        {"operation": "records.append"},
        {"scope": "user"},
    ],
    ids=["store", "step", "operation", "scope"],
)
def test_an_unknown_descriptor_is_refused_before_any_request(change):
    steps = _Recording(True, 2)
    fields = {
        "operation": "trajectory.append",
        "store": "atdp_trajectory",
        "scope": "session",
        "hop": 0,
        "tool": "text_search",
        "results": 2,
        "derived_from": "search",
        **change,
    }
    with pytest.raises(GuardConfigError) as refused:
        steps.authorize_writes([*turn_writes([{}, {}], None), WriteDescriptor(**fields)])
    assert refused.value.reason == "write_descriptor_unknown" and steps.sent == []


def test_a_worker_write_before_the_worker_ran_is_refused():
    steps = _Recording(True, 2)
    steps._answer_prov = None  # the worker step never ran (review #2)
    with pytest.raises(GuardConfigError) as refused:
        steps.authorize_writes(turn_writes([{}, {}], object()))
    assert refused.value.reason == "write_descriptor_unknown" and steps.sent == []


def test_real_turns_from_descriptors_send_todays_payloads(guarded, stores):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        _turns(
            guard_module.guarded_turn,
            lambda _guard, results, reply: turn_writes(results, reply),
        )
    assert stores == TODAYS_STORES


# E-1: the gateway's refusals are the core outcomes, with today's messages.


@pytest.mark.parametrize(
    "sub, base",
    [
        (GuardDenied, StepGateDenied),
        (GuardUnavailable, StepGateUnavailable),
        (GuardConfigError, StepGateConfigError),
        (GuardConfigError, GuardUnavailable),
        (GuardConfigError, StepGateUnavailable),
    ],
)
def test_guard_types_subclass_the_core_outcomes(sub, base):
    assert issubclass(sub, base) and isinstance(sub("r"), base)


def test_denied_is_a_permission_error_and_unavailable_is_not():
    assert isinstance(GuardDenied("r"), PermissionError)
    assert not isinstance(GuardUnavailable("r"), PermissionError)
    assert not isinstance(GuardConfigError("r"), PermissionError)


@pytest.mark.parametrize(
    "kind, text",
    [
        (GuardDenied, "denied by the ACS Guardian (deny_x)"),
        (GuardUnavailable, "no usable ACS Guardian decision (deny_x)"),
        (GuardConfigError, "no usable ACS Guardian decision (deny_x)"),
    ],
)
def test_messages_reason_and_method_are_todays(kind, text):
    exc = kind("deny_x", method="steps/userMessage")
    assert str(exc) == text and exc.args == (text,)
    assert exc.reason == "deny_x" and exc.method == "steps/userMessage"
    assert kind("deny_x").method == ""


def _route(exc: BaseException):
    app = FastAPI()

    @app.get("/q")
    async def q():
        async def trajectory():
            raise exc
            yield  # pragma: no cover

        return await sse_response(trajectory())

    return TestClient(app).get("/q")


def test_the_route_answers_403_for_a_denial_with_its_own_detail():
    response = _route(GuardDenied("denied", method="steps/userMessage"))
    assert response.status_code == 403
    assert response.json()["detail"] == GUARD_DENIED_DETAIL


@pytest.mark.parametrize("kind", [GuardUnavailable, GuardConfigError])
def test_the_route_answers_503_with_retry_after(kind):
    response = _route(kind("guardian_unreachable"))
    assert response.status_code == 503
    assert response.json()["detail"] == GUARD_UNAVAILABLE_DETAIL
    assert response.headers["Retry-After"] == "30"


REFUSALS = [
    StepGateDenied("r1", method="m1"),
    StepGateUnavailable("r2", method="m2"),
    StepGateConfigError("r3", method="m3", message="fixed text"),
    GuardDenied("r4", method="m4"),
    GuardUnavailable("r5", method="m5"),
    GuardConfigError("r6", method="m6"),
]


@pytest.mark.parametrize("exc", REFUSALS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize(
    "duplicate",
    [lambda e: pickle.loads(pickle.dumps(e)), copy.copy, copy.deepcopy],
    ids=["pickle", "copy", "deepcopy"],
)
def test_refusals_survive_pickle_and_copy(exc, duplicate):
    again = duplicate(exc)
    assert type(again) is type(exc)
    assert (again.reason, again.method, str(again), again.args) == (
        exc.reason,
        exc.method,
        str(exc),
        exc.args,
    )


# The plug-in object.


def test_the_plugin_satisfies_the_point():
    assert isinstance(plugin, StepGate)
    declaration = plugin.hera_plugin
    assert declaration.point is PluginPoint.STEP_GATE and declaration.plugin_id == "acs"


@pytest.mark.parametrize("tier", [Tier.PROFESSIONAL, Tier.ENTERPRISE])
def test_the_declaration_is_compatible_at_the_paid_tiers(tier):
    result = check_compatibility(STEP_GATE_SPEC, tier, plugin.hera_plugin)
    assert result.compatible
    assert result.available_capabilities == frozenset({"turn", "replay"})


def test_a_freshly_opened_turn_is_a_turn_handle(guarded):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        with plugin.open_turn(
            **_identity(True), permitted_tools=("text_search",), worker=False
        ) as handle:
            assert isinstance(handle, TurnHandle)
            assert isinstance(handle._guard, TurnHandle)  # TurnGuard itself (review G)
            assert (handle.query, handle.memory_context, handle.worker_query) == (None, "", None)


# AC-10: health() is check_acs_configuration, and it sends nothing (H-1).


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the health check used the network")

    monkeypatch.setattr(guard_module, "HttpTransport", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A valid client configuration; the fixture changes one variable."""
    guardian = make_guardian(tmp_path / "guardian")
    for name in (
        "GUARDIAN_ACS_KEYRING_GROUP",
        "GUARDIAN_ACS_KEYRING_OWNER",
        "GUARDIAN_ACS_TURN_BUDGET_MS",
        "GUARDIAN_ACS_REQUEST_TIMEOUT_MS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GUARDIAN_ACS_GUARDIAN_URL", url(free_port()))
    monkeypatch.setenv("GUARDIAN_ACS_KEYRING", str(guardian.keyring_path))
    monkeypatch.setenv("GUARDIAN_ACS_AUDIT_DIR", str(tmp_path / "audit"))

    def change(name, value):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value.format(tmp=tmp_path))

    return change


INVALID = [
    ("guardian_url_missing", "GUARDIAN_ACS_GUARDIAN_URL", None),
    ("guardian_url_invalid", "GUARDIAN_ACS_GUARDIAN_URL", "http://example.com/acs/v0.1"),
    ("keyring_path_invalid", "GUARDIAN_ACS_KEYRING", "relative/keyring.json"),
    ("keyring_unusable", "GUARDIAN_ACS_KEYRING", "{tmp}/no-such-keyring.json"),
    ("audit_dir_invalid", "GUARDIAN_ACS_AUDIT_DIR", "relative/audit"),
    ("keyring_sharing_incomplete", "GUARDIAN_ACS_KEYRING_GROUP", "hera"),
    ("guardian_acs_turn_budget_ms_invalid", "GUARDIAN_ACS_TURN_BUDGET_MS", "0"),
    ("guardian_acs_request_timeout_ms_invalid", "GUARDIAN_ACS_REQUEST_TIMEOUT_MS", "x"),
]


@pytest.mark.parametrize("code, name, value", INVALID, ids=[c for c, _, _ in INVALID])
def test_an_invalid_configuration_is_unhealthy_with_its_code(config, no_network, code, name, value):
    config(name, value)
    result = plugin.health()
    assert result == HealthResult(False, code)
    assert CODE.fullmatch(result.reason)


def test_a_valid_configuration_is_healthy(config, no_network):
    assert plugin.health() == HealthResult(True)


def test_every_configuration_code_matches_the_grammar():
    for code in [c for c, _, _ in INVALID] + ["keyring_sharing_invalid", INTERNAL_ERROR]:
        assert CODE.fullmatch(code), code


@pytest.fixture
def site(tmp_path):
    """A fresh directory holding only a fake distribution whose step_gate.acs
    entry point names the real plug-in object (the real one comes with
    hera-gateway's metadata, S2-21/S2-22)."""
    root = tmp_path / "site"
    info = root / "s2_04a_fake_gateway-1.0.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: s2-04a-fake-gateway\nVersion: 1.0.0\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(
        "[hera.plugins]\nstep_gate.acs = guardian.shared.acs_client.step_gate_plugin:plugin\n",
        encoding="utf-8",
    )
    return root


def test_start_up_is_active_under_a_valid_configuration(config, no_network, site):
    report = run_startup_checks(discover([str(site)]), [STEP_GATE_SPEC], Tier.PROFESSIONAL)
    (outcome,) = report.outcomes
    assert outcome.outcome is StartOutcome.ACTIVE and outcome.plugin_ids == ("acs",)


@pytest.mark.parametrize("code, name, value", INVALID[:5], ids=[c for c, _, _ in INVALID[:5]])
def test_start_up_refuses_under_an_invalid_configuration(
    config, no_network, site, code, name, value
):
    config(name, value)
    with pytest.raises(PluginStartRefused, match=f"step_gate.*unhealthy.*{code}"):
        run_startup_checks(discover([str(site)]), [STEP_GATE_SPEC], Tier.PROFESSIONAL)


def test_the_startup_hook_refuses_under_an_invalid_configuration(config, no_network, site):
    config("GUARDIAN_ACS_GUARDIAN_URL", None)
    hook = make_startup_hook(tier_provider=lambda: Tier.PROFESSIONAL, path=[str(site)])
    with pytest.raises(PluginStartRefused, match="step_gate.*unhealthy.*guardian_url_missing"):
        hook()


# A full turn through the plug-in, and RP-4.


def _sessions(guardian, tenant: str) -> list:
    """Each session's (step types, status), in the order they opened."""
    db = sqlite3.connect(guardian.root / "store" / tenant_file_name(tenant))
    rows = db.execute(
        "SELECT session_id, status FROM sessions ORDER BY opened_at, rowid"
    ).fetchall()
    db.close()
    return [
        ([e["step_type"] for e in guardian.store.entries(tenant, sid)], status)
        for sid, status in rows
    ]


def test_a_full_turn_through_the_plugin_matches_todays(guarded, stores):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        _turns(guard_module.guarded_turn, lambda g, results, reply: g.writes_for(results, reply))
        _turns(plugin.open_turn, lambda _h, results, reply: turn_writes(results, reply))
    assert stores == TODAYS_STORES + TODAYS_STORES  # every write decided, from descriptors
    for tenant in ("t", "anonymous"):
        sessions = _sessions(guardian, tenant)
        assert len(sessions) == 4
        assert sessions[2:] == sessions[:2]  # the same Guardian steps, each session sealed
        assert {status for _, status in sessions} == {"sealed"}
        assert "steps/memoryStore" in sessions[0][0]


def test_the_handle_exposes_the_decided_values(guarded):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        with plugin.open_turn(
            **_identity(True), permitted_tools=("text_search", "summarize"), worker=True
        ) as handle:
            query = handle.user_message("q?")
            assert handle.query is None
            results = handle.search(query, lambda q: [dict(RESULTS[0], ran=q)])
            assert handle.query == query and results[0]["ran"] == query
            reply = handle.worker(handle.query, results, lambda _q: answer())
            assert handle.worker_query == query
            delivered, final = handle.respond(results, reply)
            assert delivered == results and final.response.content == reply.response.content


def _replay(read):
    return plugin.replay(tenant_id="t", user_id="u", hera_session_id="s", cursor="c-1", read=read)


def test_replay_reads_nothing_when_the_read_is_denied(guarded):
    guardian, env = guarded
    Override(guardian, "steps/toolCallRequest", "deny")
    reads = []
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardDenied):
            _replay(lambda cursor: reads.append(cursor) or [])
    assert reads == []


def test_replay_returns_the_decided_steps(guarded):
    guardian, env = guarded
    reads = []
    steps = [{"event_id": "e-2", "step": 1}, {"event_id": "e-3", "step": 2}]
    with serve(guardian.core) as port:
        env(port)
        got = _replay(lambda cursor: reads.append(cursor) or [dict(s) for s in steps])
    assert got == steps and reads == ["c-1"]


@pytest.mark.parametrize("empty", [[], None])
def test_an_empty_replay_is_an_empty_list(guarded, empty):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        assert _replay(lambda _cursor: empty) == []


def test_each_replay_is_its_own_session(guarded):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        _replay(lambda _cursor: [])
        _replay(lambda _cursor: [])
    sessions = _sessions(guardian, "t")
    assert len(sessions) == 2 and {status for _, status in sessions} == {"sealed"}


# E-2 (CT-55): unexpected inside the plug-in -> unavailable; nothing else changes.


def _boom(*_args, **_kwargs):
    raise KeyError("planted-secret-text")


def _assert_internal(caught, method: str, caplog) -> None:
    exc = caught.value
    assert type(exc) is GuardUnavailable
    assert (exc.reason, exc.method) == (INTERNAL_ERROR, method)
    assert isinstance(exc.__cause__, KeyError)
    assert "planted-secret-text" not in caplog.text and "KeyError" in caplog.text


def test_an_unexpected_exception_in_a_step_is_unavailable(guarded, monkeypatch, caplog):
    guardian, env = guarded
    monkeypatch.setattr(payloads, "user_message", _boom)
    caplog.set_level(logging.DEBUG)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardUnavailable) as caught:
            with plugin.open_turn(
                **_identity(True), permitted_tools=("text_search",), worker=False
            ) as handle:
                handle.user_message("q?")
    _assert_internal(caught, "user_message", caplog)
    assert [status for _, status in _sessions(guardian, "t")] == ["sealed"]  # aborted, as today


@pytest.mark.parametrize("target, method", [("session_start", "open_turn"), ("turn_end", "finish")])
def test_an_unexpected_exception_opening_or_finishing_is_unavailable(
    guarded, monkeypatch, caplog, target, method
):
    guardian, env = guarded
    monkeypatch.setattr(payloads, target, _boom)
    caplog.set_level(logging.DEBUG)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardUnavailable) as caught:
            with plugin.open_turn(
                **_identity(True), permitted_tools=("text_search",), worker=False
            ) as handle:
                handle.user_message("q?")
    _assert_internal(caught, method, caplog)


def test_an_unexpected_exception_in_replay_is_unavailable(guarded, monkeypatch, caplog):
    guardian, env = guarded
    monkeypatch.setattr(payloads, "tool_request", _boom)
    caplog.set_level(logging.DEBUG)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardUnavailable) as caught:
            _replay(lambda _cursor: [])
    _assert_internal(caught, "replay", caplog)


def test_an_unexpected_exception_in_health_is_unavailable(monkeypatch, caplog):
    monkeypatch.setattr(plugin_module, "check_acs_configuration", _boom)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(GuardUnavailable) as caught:
        plugin.health()
    _assert_internal(caught, "health", caplog)


@pytest.mark.parametrize("raised", [ValueError("core effect"), RequestCancelled("gone")])
def test_an_effects_own_exception_passes_unchanged(guarded, raised):
    guardian, env = guarded

    def run(_query):
        raise raised

    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(type(raised)) as caught:
            with plugin.open_turn(
                **_identity(True), permitted_tools=("text_search",), worker=False
            ) as handle:
                handle.search(handle.user_message("q?"), run)
        assert caught.value is raised
        with pytest.raises(type(raised)) as caught:
            _replay(run)
        assert caught.value is raised


def test_the_blocks_own_exception_passes_unchanged(guarded):
    guardian, env = guarded
    raised = ValueError("the core's own")
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(ValueError) as caught:
            with plugin.open_turn(**_identity(True), permitted_tools=(), worker=False):
                raise raised
    assert caught.value is raised


@pytest.mark.parametrize(
    "error, kind",
    [(None, GuardDenied), (RuntimeError("x"), GuardUnavailable)],
    ids=["denied", "unavailable"],
)
def test_the_core_outcomes_pass_unchanged(guarded, error, kind):
    guardian, env = guarded
    Override(guardian, "steps/userMessage", "deny", raise_error=error)
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(kind) as caught:
            with plugin.open_turn(
                **_identity(True), permitted_tools=("text_search",), worker=False
            ) as handle:
                handle.user_message("q?")
    assert type(caught.value) is kind and caught.value.reason != INTERNAL_ERROR


# G-5 (CT-54): a step after the turn ended raises, sends nothing, runs nothing.


@pytest.fixture
def sent(monkeypatch):
    names = []
    real = GuardedSession.step

    def step(self, operation, payload, **kwargs):
        names.append(operation.name)
        return real(self, operation, payload, **kwargs)

    monkeypatch.setattr(GuardedSession, "step", step)
    return names


def _calls(effects: list) -> dict:
    def effect(*args):
        effects.append(args)
        return []

    return {
        "user_message": lambda g: g.user_message("q"),
        "read_memory": lambda g: g.read_memory(lambda: effect() or (None, "")),
        "search": lambda g: g.search("q", effect),
        "worker": lambda g: g.worker("q", [], effect),
        "respond": lambda g: g.respond([], None),
        "authorize_writes": lambda g: g.authorize_writes(turn_writes([], None)),
        "memory_records": lambda g: g.memory_records([{"record": 1}], []),
        "replay": lambda g: g.replay("c-1", effect),
    }


ENDINGS = {
    "finish": lambda g: g.finish(),
    "abort": lambda g: g.abort(GuardDenied("denied")),
    "abort_unavailable": lambda g: g.abort(GuardUnavailable("guardian_unreachable")),
}


@pytest.mark.parametrize("ending", list(ENDINGS))
@pytest.mark.parametrize("step", list(_calls([])))
def test_a_step_after_the_turn_ended_raises_and_sends_nothing(guarded, sent, ending, step):
    guardian, env = guarded
    effects = []
    # After an abort, guarded_turn's own finish on exit raises too (G-5).
    leaving = nullcontext() if ending == "finish" else pytest.raises(GuardConfigError)
    with serve(guardian.core) as port:
        env(port)
        with leaving:
            with guard_module.guarded_turn(
                **_identity(True), permitted_tools=("text_search",), worker=False
            ) as guard:
                ENDINGS[ending](guard)
                before = len(sent)
                with pytest.raises(GuardConfigError) as refused:
                    _calls(effects)[step](guard)
                assert (refused.value.reason, refused.value.method) == ("step_after_turn_end", step)
                assert len(sent) == before and effects == []
                if ending == "finish":
                    guard.finish()  # quiet
                else:
                    with pytest.raises(GuardConfigError, match="step_after_turn_end"):
                        guard.finish()
                assert len(sent) == before


@pytest.mark.parametrize("method", ["steps/turnEnd", "steps/sessionEnd"])
@pytest.mark.parametrize("step", list(_calls([])))
def test_a_step_after_a_failed_finish_raises_and_sends_nothing(guarded, sent, method, step):
    """The turn is closed once finish starts (CT-54, review #1)."""
    guardian, env = guarded
    Override(guardian, method, "deny", raise_error=RuntimeError("synthetic"))
    effects = []
    with serve(guardian.core) as port:
        env(port)
        with pytest.raises(GuardConfigError):  # guarded_turn's own finish on exit
            with guard_module.guarded_turn(
                **_identity(True), permitted_tools=("text_search",), worker=False
            ) as guard:
                with pytest.raises(GuardUnavailable):
                    guard.finish()
                before = len(sent)
                with pytest.raises(GuardConfigError) as refused:
                    _calls(effects)[step](guard)
                assert (refused.value.reason, refused.value.method) == ("step_after_turn_end", step)
                with pytest.raises(GuardConfigError, match="step_after_turn_end"):
                    guard.finish()
                assert len(sent) == before and effects == []


def test_the_plugin_handle_passes_g5_unchanged(guarded, sent):
    guardian, env = guarded
    with serve(guardian.core) as port:
        env(port)
        with plugin.open_turn(
            **_identity(True), permitted_tools=("text_search",), worker=False
        ) as handle:
            handle.finish()
            handle.finish()
            before = len(sent)
            with pytest.raises(GuardConfigError) as refused:
                handle.search("q", lambda _q: [])
            assert refused.value.reason == "step_after_turn_end" and len(sent) == before


# One replay body (review #7): today's path doesn't load the plug-in module.


def test_todays_replay_and_the_plugins_share_one_body_in_guard():
    assert plugin_module.replay_turn is guard_module.replay_turn
    source = (REPO / "guardian/shared/acs_client/replay.py").read_text(encoding="utf-8")
    assert "step_gate_plugin" not in source and "import replay_turn" in source


# The import boundary: unchanged contracts and ignore counts (S2-01).
