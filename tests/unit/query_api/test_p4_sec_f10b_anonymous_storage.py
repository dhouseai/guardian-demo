# component: p4_security_test_suite
# role: anonymous_storage_isolation_verification_gate
# consumes: guardian/query_api/service.py, guardian/auth_api/service.py,
#           guardian/shared/atdp_paths.py,
#           guardian/shared/session_owner.py, guardian/shared/query_pipeline.py,
#           guardian/shared/tenant_registration.py
# produces: pytest_results
# db_role: none

"""P4-SEC F10b (Medium): an unauthenticated /query/stream turn wrote its
session file and data-proxy record under tenants/{the body's tenant_id}/.
Anyone could therefore create, or populate, any tenant's directory, and an
anonymous turn landing between a registration's directory check and its
commit gave the new tenant anonymous data.

Now an anonymous turn runs as the server's anonymous identity in one
server-controlled root outside tenants/:
{long_term}/anonymous/sessions/anonymous~{sid}.json and
{root}/memory/long_term/anonymous/trajectories/trajectory_{sid}.jsonl. Its
paths contain no tenant or user ID, so it can't create a tenant directory at
all, which closes the registration race by construction.

The layout is spelled out literally here (not imported). The pre-fix
control ran this file's first version against a checkout from before the
fix; since F10b #4 it also imports anonymous_session.
Synthetic identities only."""

import json
import threading
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

from guardian.auth_api import service as auth_service
from guardian.query_api import service as query_service
from guardian.shared import atdp_logger, atdp_paths, query_pipeline, query_session, session_owner
from guardian.shared.anonymous_session import ANONYMOUS_SESSION_HEADER, new_anonymous_session_id
from guardian.shared.atdp_logger import ATDPTrajectoryLogger
from guardian.shared.auth_manager import AuthManager
from guardian.shared.session_owner import AnonymousDataProxy
from guardian.shared.user_memory import UserMemoryEngine
from guardian.shared.workspace_provisioner import WorkspaceProvisioner

TENANT = "p4-f10b-acme"
PASSWORD = "correct horse battery"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """query_api and auth_api on one long-term root under tmp_path, in the
    production layout (no storage_dir): the provisioner's tenants/, the
    session files' default root, and the data proxy's and memory's
    workspace root."""
    long_term = tmp_path / "memory" / "long_term"
    monkeypatch.setattr(atdp_paths, "DEFAULT_LONG_TERM_DIR", long_term)
    proxy_for, memory_for = query_pipeline.data_proxy_for, query_pipeline.turn_memory
    monkeypatch.setattr(query_pipeline, "data_proxy_for", lambda _s, a: proxy_for(tmp_path, a))
    monkeypatch.setattr(query_pipeline, "turn_memory", lambda _s, t, u: memory_for(tmp_path, t, u))
    auth_manager = AuthManager(redis_client=fakeredis.FakeRedis())
    provisioner = WorkspaceProvisioner(base_dir=str(long_term))
    for module in (auth_service, query_service):
        monkeypatch.setattr(module, "auth_manager", auth_manager)
        monkeypatch.setattr(module, "provisioner", provisioner)
    monkeypatch.setattr(
        auth_service, "memory_engine", UserMemoryEngine(workspace_root=str(tmp_path))
    )

    class Env:
        root = tmp_path
        tenants = long_term / "tenants"
        anonymous = long_term / "anonymous"
        sessions = long_term / "anonymous" / "sessions"
        records = long_term / "anonymous" / "trajectories"
        query = TestClient(query_service.app, raise_server_exceptions=False)
        auth = TestClient(auth_service.app)

        def anonymous_turn(self, tenant_id=TENANT, session_id="s-1", client="anon", **body):
            body = {"query": "relativity", "tenant_id": tenant_id, "session_id": session_id, **body}
            return self.query.post("/query/stream", json=body, headers={"x-client-id": client})

        def register(self, email, tenant_id=TENANT):
            body = {"email": email, "password": PASSWORD, "tenant_id": tenant_id}
            return self.auth.post("/auth/register", json=body)

        def headers(self, email):
            response = self.auth.post("/auth/token", json={"email": email, "password": PASSWORD})
            return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return Env()


def files(root):
    """Every file under root except the registry, as relative paths."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and "registry" not in p.name
    )


def snapshot(root):
    return {p: p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def issued(response):
    """The session ID HERA issued for an anonymous turn (F10b #4)."""
    return response.headers[ANONYMOUS_SESSION_HEADER]


# ---------------------------------------------------------- anonymous isolation
def test_a_forged_tenant_id_creates_no_tenant_storage(env):
    response = env.anonymous_turn(user_id="victim-user")

    assert response.status_code == 200 and response.text.startswith("event: step\n")
    assert not env.tenants.exists()  # no tenant directory, not even an empty one
    sid = issued(response)
    session = read(env.sessions / f"anonymous~{sid}.json")
    assert session["tenant_id"] == "anonymous" and "user_id" not in session
    record = json.loads((env.records / f"trajectory_{sid}.jsonl").read_text(encoding="utf-8"))
    assert (record["tenant_id"], record["user_id"]) == ("anonymous", "anonymous")
    # The name was never squatted: the real first registrant still gets it.
    assert env.register("founder@example.com").status_code == 201


def test_an_existing_tenants_storage_is_unchanged(env):
    """Its tenant, user and session named in the body: the tenant's tree,
    including the owner's session s-1, is byte-identical afterwards."""
    user_id = env.register("owner@example.com").json()["user_id"]
    owner = env.query.post(
        "/query/stream",
        json={"query": "relativity", "session_id": "s-1"},
        headers={**env.headers("owner@example.com"), "x-client-id": "owner"},
    )
    assert owner.status_code == 200
    before = snapshot(env.tenants)
    assert any(p.name == "s-1.json" for p in before)  # the owner's session is in the tree

    sids = set()
    for tenant_id in (TENANT, TENANT.upper()):
        response = env.anonymous_turn(tenant_id, "s-1", user_id=user_id)
        assert response.status_code == 200
        sids.add(issued(response))

    assert snapshot(env.tenants) == before
    assert len(sids) == 2 and "s-1" not in sids  # F10b #4: HERA's IDs, not the body's
    assert all(read(env.sessions / f"anonymous~{s}.json")["step_count"] == 1 for s in sids)


@pytest.mark.parametrize(
    "body, status",
    [
        ({"tenant_id": "P4-F10B-ACME"}, 200),  # a case variant
        ({"tenant_id": "p4-f10b-acme", "user_id": "../../../escape"}, 200),
        ({"tenant_id": "p4-f10b-acme", "user_id": "..\\..\\escape"}, 200),
        ({"tenant_id": "../p4-f10b-acme"}, 400),
        ({"tenant_id": "a/b"}, 400),
        ({"tenant_id": ".."}, 400),
        ({"tenant_id": "NUL"}, 400),
        ({"tenant_id": "tenant.a"}, 400),
        ({"tenant_id": ""}, 400),
        ({"tenant_id": TENANT, "session_id": "../escape"}, 400),
        ({"tenant_id": TENANT, "session_id": "a/b"}, 400),
    ],
)
def test_malformed_identities_cannot_leave_the_anonymous_root(env, body, status):
    response = env.anonymous_turn(**body)

    assert response.status_code == status
    written = files(env.root)
    if status == 200:
        assert written and all(
            p.startswith(str(Path("memory/long_term/anonymous"))) for p in written
        )
    else:
        assert written == []  # a refused turn writes nothing anywhere
    assert not env.tenants.exists()


def test_a_rejected_anonymous_turn_has_no_side_effects(env):
    """The capability gate refuses it (403) before either logger writes."""
    response = env.anonymous_turn(permitted_tools=["some_other_tool"])

    assert response.status_code == 403
    assert files(env.root) == []


def test_the_path_boundary_ignores_the_tenant_for_anonymous_writers(env):
    """Enforced where every writer resolves its path and stamp, not only on
    the route: an anonymous logger built with a victim's tenant writes only in
    the anonymous root, stamped "anonymous" (review #1), so the session stays
    usable by every later anonymous turn and owner check."""
    sid = new_anonymous_session_id()
    logger = ATDPTrajectoryLogger(sid, TENANT, anonymous=True)
    logger.log_step("o", {"hop": 0}, {"tool": "text_search"}, [], 0.0, {})

    assert logger.storage_file == env.sessions / f"anonymous~{sid}.json"
    session = read(logger.storage_file)
    assert session["tenant_id"] == "anonymous" and "user_id" not in session
    assert session["steps"][0]["metadata"]["tenant_id"] == "anonymous"
    assert not env.tenants.exists()
    with query_session.claim_session(TENANT, sid, None, "victim", False):
        reopened = session_owner.open_owned_session("other-tenant", sid, None, "x", False)
    assert reopened.step_count == 1 and reopened.tenant_id == "anonymous"
    continued = env.anonymous_turn(TENANT, sid)
    assert continued.status_code == 200 and issued(continued) == sid
    assert read(logger.storage_file)["step_count"] == 2
    assert atdp_logger.session_file_path(TENANT, "s-9", anonymous=False).parent == (
        env.tenants / TENANT / "atdp_trajectories"
    )


def test_the_anonymous_proxy_stamps_its_own_identity_in_one_records_dir(env):
    """Review #2: a caller's tenant and user never reach an anonymous record.
    Review #5: the default records directory is atdp_paths' one definition,
    beside the anonymous session files."""
    proxy = AnonymousDataProxy()
    result = proxy.intercept_step(
        tenant_id="victim-tenant",
        user_id="victim-user",
        session_id="s-7",
        model_id="text_search_engine",
        step_number=0,
        observation_raw="[]",
        hidden_thought="{}",
        action_name="text_search",
        action_payload="text_search('q')",
        action_outcome="[]",
        scalar_reward=0.0,
        permitted_tools=["text_search"],
    )

    assert atdp_paths.anonymous_records_dir() == env.records
    assert Path(result["trajectory_path"]) == env.records / "trajectory_s-7.jsonl"
    record = json.loads((env.records / "trajectory_s-7.jsonl").read_text(encoding="utf-8"))
    assert (record["tenant_id"], record["user_id"]) == ("anonymous", "anonymous")
    assert not env.tenants.exists()


@pytest.mark.parametrize("spelling", ["anonymous", "Anonymous", "ANONYMOUS"])
def test_the_anonymous_tenant_id_cannot_be_registered(env, spelling):
    """Review #3: the anonymous stamp is reserved in every spelling, refused
    before anything is written."""
    assert env.register("squatter@example.com", spelling).status_code == 409
    login = {"email": "squatter@example.com", "password": PASSWORD}
    assert env.auth.post("/auth/token", json=login).status_code == 401
    assert files(env.tenants) == []


def test_a_legacy_tenant_named_anonymous_is_never_merged(env):
    """Review #3: a tenant directory named "anonymous" from before the rule
    stays as it is; anonymous turns don't write into it."""
    legacy = env.tenants / "anonymous" / "users" / "u-legacy" / "state.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}", encoding="utf-8")
    before = snapshot(env.tenants / "anonymous")

    response = env.anonymous_turn("anonymous", "s-1")
    assert response.status_code == 200
    assert env.register("late@example.com", "anonymous").status_code == 409
    assert snapshot(env.tenants / "anonymous") == before
    assert (env.sessions / f"anonymous~{issued(response)}.json").is_file()


def test_a_normal_anonymous_session_still_works(env):
    """The Milestone 17 contract within the anonymous namespace: turns
    continue one session, unowned, with no worker hop. F10b #4: the first
    turn's issued ID is what continues it."""
    first = env.anonymous_turn(session_id="chat-1")
    second = env.anonymous_turn(session_id=issued(first))

    assert first.status_code == second.status_code == 200
    assert "event: step" in first.text and "event: step" in second.text
    sid = issued(first)
    assert issued(second) == sid
    session = read(env.sessions / f"anonymous~{sid}.json")
    assert session["step_count"] == 2 and "user_id" not in session
    records = (env.records / f"trajectory_{sid}.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 2


# ---------------------------------------------------------- the registration race
def test_an_anonymous_turn_inside_the_registration_window_does_not_join_the_tenant(
    env, monkeypatch
):
    """Deterministic: anonymous turns naming the tenant (both spellings) run
    exactly between registration's directory check and its commit. The
    registration still succeeds, and the new tenant holds only its own
    workspace."""
    real_check = WorkspaceProvisioner.tenant_directory_exists
    raced = []

    def check_then_race(provisioner, tenant_id):
        exists = real_check(provisioner, tenant_id)
        for spelling in (tenant_id, tenant_id.upper()):
            raced.append(env.anonymous_turn(spelling, "race", client=f"race-{spelling}"))
        return exists

    monkeypatch.setattr(WorkspaceProvisioner, "tenant_directory_exists", check_then_race)
    response = env.register("founder@example.com")

    assert response.status_code == 201
    user_id = response.json()["user_id"]
    tenant_files = files(env.tenants)
    assert tenant_files and all(
        p.startswith(str(Path(TENANT) / "users" / user_id)) for p in tenant_files
    ), tenant_files
    assert [r.status_code for r in raced] == [200, 200]
    for sid in {issued(r) for r in raced}:
        assert read(env.sessions / f"anonymous~{sid}.json")["step_count"] == 1


def test_concurrent_anonymous_turns_never_reach_a_tenant_being_registered(env):
    """Threads: anonymous turns naming the tenant run while it registers, in
    several rounds (one tenant per round). Every registration wins, and no
    tenant ever holds anything but its registrant's workspace."""
    for round_number in range(3):
        tenant_id = f"{TENANT}-{round_number}"
        start = threading.Barrier(5)
        results = {}

        def anonymous(index, tenant_id=tenant_id, start=start, results=results):
            start.wait()
            response = env.anonymous_turn(tenant_id, f"r{index}", client=f"c{index}")
            results[index] = response.status_code

        def register(tenant_id=tenant_id, start=start, results=results):
            start.wait()
            results["register"] = env.register(f"founder-{tenant_id}@example.com", tenant_id)

        threads = [threading.Thread(target=anonymous, args=(i,)) for i in range(4)]
        threads.append(threading.Thread(target=register))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        registration = results.pop("register")
        assert registration.status_code == 201 and set(results.values()) == {200}
        user_id = registration.json()["user_id"]
        tenant_files = files(env.tenants / tenant_id)
        assert tenant_files and all(
            p.startswith(str(Path("users") / user_id)) for p in tenant_files
        )
