# component: query_api
# role: write_route_authentication
# consumes: guardian/shared/auth_manager.py (verified_claims, AuthUnavailable; the manager
#           through guardian/query_api/service.py's auth_manager)
# produces: require_caller
# db_role: none

"""P4-SEC F04: query_api's write outside /query/stream needs a verified
caller. Before, POST /ingest (state.json and the event broker) took anyone's
request.

- /ingest: any verified access token (require_caller), else 401. The route
  records the caller's tenant_id and sub with what it writes, and rate-limits
  per caller only once the token is verified.

A token is verified by auth_manager.verified_claims with service.auth_manager,
read per request, as /query/stream's is, so its claims always carry string
tenant_id and sub. A verification that can't reach the revocation store is
a 503, as service.py's Redis handler answers. The Vite Query Console is
anonymous, so it no longer calls /ingest (F04)."""

from typing import Optional

from fastapi import Header, HTTPException

from guardian.shared import auth_manager


def require_caller(authorization: Optional[str] = Header(default=None)) -> dict:
    """The verified access token's claims, or 401 (503: revocation store down)."""
    from guardian.query_api import service  # read per request: tests replace it

    try:
        return auth_manager.verified_claims(authorization, service.auth_manager)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except auth_manager.AuthUnavailable as exc:
        raise HTTPException(
            status_code=503, detail="session store unavailable", headers={"Retry-After": "5"}
        ) from exc
