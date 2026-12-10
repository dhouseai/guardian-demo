# component: p4_security_test_suite
# role: query_api_write_route_authentication_gate
# consumes: guardian/query_api/service.py, guardian/query_api/write_auth.py,
#           guardian/shared/auth_manager.py
# produces: pytest_results
# db_role: none

"""P4-SEC F04 (Medium): POST /ingest was an unauthenticated write
(state.json and the event broker).

Now /ingest needs a verified access token (401). A refusal writes nothing.
Code review (2026-10-22): /ingest is rate-limited per verified caller only
after authentication, and what it writes records that caller.
Real tokens from a fakeredis AuthManager; the directory's dependency
override (conftest.verified_ingest_caller) is removed here. Synthetic data."""

import jwt
import pytest
import redis
from fastapi.testclient import TestClient

from guardian.query_api import service
from guardian.query_api.write_auth import require_caller
from guardian.shared import query_api_state
from guardian.shared.event_broker import SQLiteWALBroker
from guardian.shared.event_pb2 import QueryIngestedEvent
from tests.unit.query_api.write_auth_support import CONSUMER, bearer

INGEST = {"query": "select 1", "client_id": "client-f04"}


@pytest.fixture(autouse=True)
def real_auth(verified_ingest_caller):
    service.app.dependency_overrides.pop(require_caller, None)


@pytest.fixture
def env(tmp_path, monkeypatch):
    broker = SQLiteWALBroker(db_path=tmp_path / "events.db")
    published = []
    monkeypatch.setattr(service, "broker", broker)
    original = broker.publish_event
    monkeypatch.setattr(broker, "publish_event", lambda *a: published.append(a) or original(*a))

    class Env:
        client = TestClient(service.app, raise_server_exceptions=False)
        events = published

    return Env()


def state_written():
    return query_api_state.STATE_FILE.exists()


# ------------------------------------------------------------------ /ingest


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer not.a.jwt"},
    ],
)
def test_ingest_without_a_verified_token_is_refused_and_writes_nothing(env, headers):
    response = env.client.post("/ingest", json=INGEST, headers=headers)

    assert response.status_code == 401
    assert env.events == [] and not state_written()


def test_ingest_with_a_token_signed_by_another_key_is_refused(env, monkeypatch):
    bearer(monkeypatch)  # the service's verifier
    forged = jwt.encode(
        {"sub": "u", "tenant_id": "t", "iat": 1, "exp": 4_000_000_000},
        "attacker-secret",
        algorithm="HS256",
    )
    headers = {"Authorization": f"Bearer {forged}"}
    response = env.client.post("/ingest", json=INGEST, headers=headers)
    assert response.status_code == 401 and env.events == []


def test_ingest_with_a_revoked_token_is_refused(env, monkeypatch):
    headers = bearer(monkeypatch)
    jti = service.auth_manager.verify_access_token(headers["Authorization"][7:])["jti"]
    service.auth_manager.blacklist_access_token(jti, 900)
    assert env.client.post("/ingest", json=INGEST, headers=headers).status_code == 401


def test_ingest_with_a_verified_token_is_accepted(env, monkeypatch):
    response = env.client.post("/ingest", json=INGEST, headers=bearer(monkeypatch))

    assert response.status_code == 202
    assert len(env.events) == 1 and state_written()


def test_a_real_key_token_with_a_non_string_tenant_is_refused(env, monkeypatch):
    bearer(monkeypatch)
    claims = {"sub": "u", "tenant_id": 7, "iat": 1, "exp": 4_000_000_000, "jti": "j"}
    token = jwt.encode(claims, service.auth_manager._private_key_pem, algorithm="RS256")
    response = env.client.post("/ingest", json=INGEST, headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401 and env.events == []


def test_unauthenticated_requests_use_up_no_one_s_rate_window(env, monkeypatch):
    """Review: the limiter ran before authentication, so a tokenless flood
    naming a victim's client_id locked the victim out."""
    monkeypatch.setattr(service, "RATE_LIMIT_MAX", 2)
    for _ in range(5):
        assert env.client.post("/ingest", json=INGEST).status_code == 401
    assert service._rate_windows == {}
    assert env.client.post("/ingest", json=INGEST, headers=bearer(monkeypatch)).status_code == 202


def test_another_caller_naming_the_same_client_id_has_its_own_window(env, monkeypatch):
    monkeypatch.setattr(service, "RATE_LIMIT_MAX", 2)
    attacker = bearer(monkeypatch, user_id="user-attacker")
    for _ in range(2):
        assert env.client.post("/ingest", json=INGEST, headers=attacker).status_code == 202
    assert env.client.post("/ingest", json=INGEST, headers=attacker).status_code == 429

    token = service.auth_manager.create_access_token("user-victim", "tenant-f04", CONSUMER)
    victim = {"Authorization": f"Bearer {token}"}
    assert env.client.post("/ingest", json=INGEST, headers=victim).status_code == 202


def test_a_caller_cannot_escape_its_window_by_changing_client_id(env, monkeypatch):
    """Second review: the window was per caller and client_id, so a fresh
    client_id on each request was never limited."""
    monkeypatch.setattr(service, "RATE_LIMIT_MAX", 2)
    headers = bearer(monkeypatch)
    for i in range(2):
        body = {**INGEST, "client_id": f"client-{i}"}
        assert env.client.post("/ingest", json=body, headers=headers).status_code == 202
    body = {**INGEST, "client_id": "client-fresh"}
    assert env.client.post("/ingest", json=body, headers=headers).status_code == 429


def test_the_write_records_the_verified_caller(env, monkeypatch):
    """Review: client_id is the caller's own label; who wrote it is the token's."""
    headers = bearer(monkeypatch, tenant_id="tenant-f04", user_id="user-f04")
    assert env.client.post("/ingest", json=INGEST, headers=headers).status_code == 202

    trace = query_api_state.load_state()["execution_traces"][-1]
    assert (trace["tenant_id"], trace["user_id"], trace["client_id"]) == (
        "tenant-f04",
        "user-f04",
        "client-f04",
    )
    event = QueryIngestedEvent.FromString(env.events[0][2])
    assert (event.tenant_id, event.user_id) == ("tenant-f04", "user-f04")


def test_an_unreachable_revocation_store_is_a_503_not_a_pass(env, monkeypatch):
    headers = bearer(monkeypatch)

    def down(_token):
        raise redis.exceptions.ConnectionError("down")

    monkeypatch.setattr(service.auth_manager, "verify_access_token", down)
    response = env.client.post("/ingest", json=INGEST, headers=headers)
    assert response.status_code == 503 and env.events == []
