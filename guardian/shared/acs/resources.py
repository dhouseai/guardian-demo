# component: shared_acs
# role: acs_hera_resource_uris
# consumes: none
# produces: CORPUS, WORKER_ROLE, ANONYMOUS_RECORDS, segment, user_resource, session_resource,
#           anonymous_session_resource, in_scope
# db_role: none

"""HERA's resource identifiers on the ACS wire (pinned §11: "Resource
identifiers MUST use URI form"). One module for both parties, so the client
names a resource exactly as the Guardian's scope check expects it.

Every identifier segment is percent-encoded with no safe characters, so a
"/" (or "..") in a user or session id can never land a resource under
another identity's prefix."""

from urllib.parse import quote

CORPUS = "hera://corpus/shared"
WORKER_ROLE = "hera://model-host/role/worker"
ANONYMOUS_RECORDS = "hera://anonymous/records"


def segment(value: str) -> str:
    return quote(value, safe="")


def user_prefix(tenant_id: str, user_id: str) -> str:
    return f"hera://tenant/{segment(tenant_id)}/user/{segment(user_id)}/"


def session_prefix(tenant_id: str, hera_session_id: str) -> str:
    return f"hera://tenant/{segment(tenant_id)}/session/{segment(hera_session_id)}/"


def anonymous_prefix(hera_session_id: str) -> str:
    return f"hera://anonymous/session/{segment(hera_session_id)}/"


def user_resource(tenant_id: str, user_id: str, name: str) -> str:
    return user_prefix(tenant_id, user_id) + name


def session_resource(tenant_id: str, hera_session_id: str, name: str) -> str:
    return session_prefix(tenant_id, hera_session_id) + name


def anonymous_session_resource(hera_session_id: str, name: str) -> str:
    return anonymous_prefix(hera_session_id) + name


def in_scope(resource: str, *, tenant_id: str, user_id: str, hera_session_id: str,
             authenticated: bool) -> bool:
    """Whether a resource is inside this identity's scope (Guardian policy).
    A dot segment ("." or "..") is never in scope: a prefix match must not
    accept a path that names another identity once normalised."""
    if resource in (CORPUS, WORKER_ROLE):
        return True
    if any(part in (".", "..") for part in resource.split("/")[2:]):
        return False
    if not authenticated:
        return resource == ANONYMOUS_RECORDS or resource.startswith(
            anonymous_prefix(hera_session_id))
    return resource.startswith((user_prefix(tenant_id, user_id),
                                session_prefix(tenant_id, hera_session_id)))
