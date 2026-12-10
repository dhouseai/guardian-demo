# component: llm_client
# role: llm_endpoint_classification
# consumes: none
# produces: LOCAL_HOSTS, MODEL_HOST_URL_ENV, MODEL_HOST_TOKEN_ENV, is_local_endpoint,
#           is_model_host_endpoint, origin
# db_role: none

"""Which kind of endpoint an llm_client base_url is (split out of
llm_client.py, which re-exports every name here).

A local endpoint (LOCAL_HOSTS) reserves VRAM per request, unless it's the
model host (GUARDIAN_MODEL_HOST_URL, HERA-024-SUB-6B), which holds each loaded
model's resident reservation itself; anything else is a cloud endpoint.
"""

import urllib.parse
from typing import Optional, Tuple

MODEL_HOST_URL_ENV = "GUARDIAN_MODEL_HOST_URL"
MODEL_HOST_TOKEN_ENV = "GUARDIAN_MODEL_HOST_TOKEN"

# This machine's names. One set for both checks: a URL is local (and
# reserves VRAM) exactly when it's loopback for model-host matching, where
# "localhost" and "127.0.0.1" also identify the same host.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def is_local_endpoint(base_url: str, local_hosts: frozenset = LOCAL_HOSTS) -> bool:
    hostname = urllib.parse.urlparse(base_url).hostname
    return (hostname or "").lower() in local_hosts


def origin(url: str) -> Tuple[str, str, Optional[int]]:
    """(scheme, host, port). ValueError for a malformed URL or port."""
    parsed = urllib.parse.urlparse(url)
    port = parsed.port or {"http": 80, "https": 443}.get(parsed.scheme)
    host = (parsed.hostname or "").lower()
    if not parsed.scheme or not host:
        raise ValueError(f"not an absolute URL: {url!r}")
    return parsed.scheme, "loopback" if host in LOCAL_HOSTS else host, port


def is_model_host_endpoint(base_url: str, model_host_url: Optional[str]) -> bool:
    """True when base_url is the model host (same scheme, host and port;
    loopback names are equivalent). False if either URL is malformed."""
    if not model_host_url:
        return False
    try:
        return origin(base_url) == origin(model_host_url)
    except ValueError:
        return False
