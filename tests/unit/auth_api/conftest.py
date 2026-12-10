# component: auth_api_test_suite
# role: gateway_test_isolation
# consumes: guardian/auth_api/service.py
# produces: pytest_fixtures
# db_role: none

import fakeredis
import pytest
from fastapi.testclient import TestClient

from guardian.auth_api import service
from guardian.shared.auth_manager import AuthManager
from guardian.shared.user_memory import UserMemoryEngine
from guardian.shared.workspace_provisioner import WorkspaceProvisioner


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Gives every test its own fakeredis-backed AuthManager, a
    WorkspaceProvisioner rooted under tmp_path, and a UserMemoryEngine
    rooted under tmp_path. service.py's module-level
    auth_manager/provisioner/memory_engine are process-wide singletons
    (the defaults write under the real repo's memory/long_term/tenants/
    tree) — swapping them out here is this suite's equivalent of
    tests/unit/query_api/conftest.py resetting service._rate_windows
    between tests, just for three objects instead of a dict."""
    test_auth_manager = AuthManager(redis_client=fakeredis.FakeRedis())
    test_provisioner = WorkspaceProvisioner(base_dir=str(tmp_path))
    test_memory_engine = UserMemoryEngine(workspace_root=str(tmp_path))
    monkeypatch.setattr(service, "auth_manager", test_auth_manager)
    monkeypatch.setattr(service, "provisioner", test_provisioner)
    monkeypatch.setattr(service, "memory_engine", test_memory_engine)
    return TestClient(service.app)
