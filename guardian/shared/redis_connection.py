# component: shared_mimo_hub
# role: redis_connection_factory
# consumes: redis
# produces: get_redis_client
# db_role: none

"""Redis connection factory (HERA-REM-001-SUB-2).

The VRAM-gated modules this was written for (in the original project,
not in this repository) accepted an optional `redis_client` constructor parameter and
degraded to "skip the lock entirely" when it was None — the gap this
closed is that no gateway entry point (such as query_api's service.py) ever
actually constructed and injected a real
one, so Physical Law #4 never took effect outside a test that hands in
a fakeredis client by hand.

get_redis_client() constructs a REAL redis-py client (the `redis`
package is genuinely installed in this repo's environment, not mocked)
pointed at GUARDIAN_REDIS_URL (default redis://localhost:6379/0), then
PINGs it once with a short timeout to confirm a server is actually
listening before handing it back. This repo's dev environment has no
live Redis server running, so that ping currently fails here and this
returns None — the exact same "gateway constructed with
redis_client=None" degrade path those modules
document as safe and intentional (VRAM guardrails are skipped, not
crashed past, when there is nothing to lock against). Any environment
that DOES run a real Redis server at that URL gets real Law #4
enforcement the moment it becomes reachable, with no code change
required on either side — the injection point already exists.
"""

import os
from typing import Callable, Optional

import redis

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
_CONNECT_TIMEOUT_SECONDS = 0.5


def get_redis_client(url: Optional[str] = None) -> Optional[redis.Redis]:
    """Returns a live, PING-verified redis.Redis client, or None if no
    server is actually reachable at the configured URL — callers already
    treat None exactly like a redis-less deployment (see module
    docstring), so this never raises for the "no server running" case."""
    resolved_url = url or os.environ.get("GUARDIAN_REDIS_URL", DEFAULT_REDIS_URL)
    client = redis.Redis.from_url(
        resolved_url,
        socket_connect_timeout=_CONNECT_TIMEOUT_SECONDS,
        socket_timeout=_CONNECT_TIMEOUT_SECONDS,
    )
    try:
        client.ping()
    except redis.exceptions.RedisError:
        return None
    return client


def required_redis_factory() -> Optional[Callable[[], Optional[redis.Redis]]]:
    """get_redis_client when GUARDIAN_REDIS_URL is configured — the deployment
    then expects Redis, so AuthManager must not silently fall back to its
    in-process store (auth_manager.AuthManager's redis_factory) — else None
    (dev without Redis keeps the degrade path)."""
    return get_redis_client if os.environ.get("GUARDIAN_REDIS_URL") else None
