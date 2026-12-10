# component: query_api_test_suite
# role: write_route_test_tokens
# consumes: guardian/query_api/service.py, guardian/shared/auth_manager.py
# produces: bearer
# db_role: none

"""P4-SEC F04: a real access token for query_api's write route (/ingest),
minted by a fakeredis-backed AuthManager that replaces service.auth_manager
for the test. Synthetic identities."""

import fakeredis

from guardian.query_api import service
from guardian.shared.auth_manager import AuthManager

CONSUMER = "USER_ROLE_CONSUMER"


def bearer(monkeypatch, tenant_id="tenant-f04", role=CONSUMER, user_id="user-f04") -> dict:
    """Authorization headers carrying a verified token for tenant_id/role."""
    manager = AuthManager(redis_client=fakeredis.FakeRedis())
    monkeypatch.setattr(service, "auth_manager", manager)
    token = manager.create_access_token(user_id=user_id, tenant_id=tenant_id, role=role)
    return {"Authorization": f"Bearer {token}"}
