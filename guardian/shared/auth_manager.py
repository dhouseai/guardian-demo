# component: shared_mimo_hub
# role: authentication_and_jwt_manager
# consumes: guardian/shared/user_workspace_pb2.py, guardian/shared/jwt_key_config.py, argon2, jwt,
#           redis
# produces: AuthManager, REQUIRED_CLAIMS, MUTATING_ROLES, verified_claims, AuthUnavailable
# db_role: redis_and_sqlite_read_write

"""RS256 JWT issuance/verification, Argon2id password hashing, and
refresh-token lifecycle management (HERA-016-SUB-1).

Follows this repo's established redis_client=None degrade pattern
(as in redis_connection.py): a caller that injects a
real (or fakeredis) client gets refresh tokens and revocations tracked in
Redis with real TTLs; a caller that passes nothing falls back to an
in-memory store scoped to this instance so the manager still works (just
without cross-process/cross-restart durability) in a dev environment with
no live Redis server.

Access-token revocation-by-jti (looked up under `revoked_tokens:{jti}`) is
supported here so a Thin Gateway can blacklist a specific access token, but
populating that Redis key is the gateway's job (HERA-016-SUB-3), not this
class's — revoke_refresh_token only ever receives a refresh token, so it
has no way to know which access token(s) a caller currently holds.

HERA-019: guardian/auth_api/service.py (issuer) and guardian/query_api/service.py
(verifier, added in Milestone 19) each construct their own AuthManager()
with no explicit keys. Without a shared keypair, each instance's
resolve_rsa_keypair call (guardian/shared/jwt_key_config.py) generates its
OWN random RSA key, and a token one process signs would fail RS256
verification in the other — a real deployment running them as
separate processes needs the SAME keys in both.
GUARDIAN_JWT_PRIVATE_KEY_PEM/GUARDIAN_JWT_PUBLIC_KEY_PEM let ops configure
that once via shared config/secrets, without changing any call site: a
caller that already passes explicit key bytes (tests wanting full
isolation, e.g.) is unaffected, and a caller in a dev environment with
neither the env vars nor explicit keys set keeps today's
per-instance-ephemeral-keypair behavior unchanged.

HERA-022 (deployment): each key may instead be given as a file path in
GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE / GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE (Docker
secrets mount them under /run/secrets). Only the issuer (auth_api) needs
the private key — the public key is derived from it — while verifiers
(query_api, graph) are given only the public key and run verify-only, so
a compromised verifier can't mint tokens. See .env.example and
docker-compose.prod.yml.

P4-SEC F17 review: a configured key fails closed at construction. An
empty file, a PEM that isn't an RSA key, or a public key that doesn't
match the private key raises KeyConfigError (a missing file raises
FileNotFoundError). Only the fully unconfigured case without
GUARDIAN_JWT_KEY_ROLE (tests, standalone runs) keeps the random dev keypair;
compose sets the role on every JWT service (guardian/shared/jwt_key_config.py).

P4-SEC F09: verify_access_token requires REQUIRED_CLAIMS (exp, iat, sub,
tenant_id, jti); a token without one is a jwt.MissingRequiredClaimError, a
PyJWTError like every other refusal, so callers' 401 mapping is unchanged.
jti is required because revocation is by jti: a token without one could
never be revoked (F09 review).
"""

import hashlib
import logging
import secrets
import threading
import time
import uuid
from typing import Any, Callable, Dict, Optional

import jwt
import redis
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from guardian.shared.jwt_key_config import KeyConfigError, resolve_rsa_keypair

ACCESS_TOKEN_TTL_SECONDS = 15 * 60
REFRESH_TOKEN_TTL_SECONDS = 7 * 24 * 60 * 60
# P4-SEC F09: an access token missing any of these is refused, even if it is
# signed with the real key (create_access_token always sets them).
REQUIRED_CLAIMS = ("exp", "iat", "sub", "tenant_id", "jti")
# The roles that may change tenant-level state (query_api's write_auth).
MUTATING_ROLES = frozenset({"USER_ROLE_DEVELOPER", "USER_ROLE_TENANT_ADMIN"})


# While a required Redis is unreachable, a background reconnect starts at
# most this often; no request ever waits on a connect.
REDIS_RETRY_INTERVAL_SECONDS = 5.0

__all__ = ["AuthManager", "KeyConfigError"]

logger = logging.getLogger("auth_manager")


def _refresh_token_key(refresh_token: str) -> str:
    return f"refresh_token:{hashlib.sha256(refresh_token.encode()).hexdigest()}"


class AuthUnavailable(Exception):
    """Token revocation state could not be checked (Redis error)."""


def verified_claims(authorization: Optional[str], auth_manager: Any) -> Dict[str, Any]:
    """The claims of a verified Bearer token, which always include string
    tenant_id and sub claims. ValueError for a missing/invalid token or one
    lacking them; AuthUnavailable if the revocation check can't reach Redis."""
    if not authorization or not authorization.startswith("Bearer "):
        raise ValueError("missing Bearer token")
    try:
        claims = auth_manager.verify_access_token(authorization.removeprefix("Bearer "))
    except jwt.PyJWTError as exc:
        raise ValueError("invalid or expired access token") from exc
    except redis.exceptions.RedisError as exc:
        raise AuthUnavailable("token revocation store unavailable") from exc
    if not isinstance(claims.get("tenant_id"), str) or not isinstance(claims.get("sub"), str):
        raise ValueError("access token lacks tenant_id/sub claims")
    return claims


class AuthManager:
    def __init__(
        self,
        redis_client: Optional[Any] = None,
        private_key_pem: Optional[bytes] = None,
        public_key_pem: Optional[bytes] = None,
        redis_factory: Optional[Callable[[], Optional[Any]]] = None,
    ):
        """redis_factory (see redis_connection.required_redis_factory) marks
        Redis as required: if redis_client is None — Redis was unreachable
        at startup — the factory is retried in a background thread, and
        until it connects every Redis-backed call raises
        redis.exceptions.ConnectionError at once (callers answer 503)
        instead of silently using the in-process fallback, which would miss
        revocations other services stored in Redis. The reconnect never
        runs on the caller's thread, so it can't stall an async route's
        event loop."""
        self.redis_client = redis_client
        self._redis_factory = redis_factory
        self._next_redis_attempt = 0.0
        self._redis_attempt_lock = threading.Lock()
        self._reconnect_thread: Optional[threading.Thread] = None
        self._hasher = PasswordHasher()
        self._private_key_pem, self._public_key_pem = resolve_rsa_keypair(
            private_key_pem, public_key_pem
        )
        # Only ever populated/read when redis_client is None — see module docstring.
        self._local_refresh_tokens: Dict[str, str] = {}
        self._local_revoked_jtis: set = set()

    def _redis(self) -> Optional[Any]:
        """The Redis client, None for the in-process fallback. Raises
        redis.exceptions.ConnectionError while a required Redis is down,
        after making sure a background reconnect is due or running."""
        if self.redis_client is not None or self._redis_factory is None:
            return self.redis_client
        self._start_reconnect()
        raise redis.exceptions.ConnectionError("Redis is required but unreachable; reconnecting")

    def _start_reconnect(self) -> None:
        with self._redis_attempt_lock:
            running = self._reconnect_thread is not None and self._reconnect_thread.is_alive()
            if running or time.monotonic() < self._next_redis_attempt:
                return
            self._next_redis_attempt = time.monotonic() + REDIS_RETRY_INTERVAL_SECONDS
            self._reconnect_thread = threading.Thread(
                target=self._reconnect, name="auth-redis-reconnect", daemon=True
            )
            self._reconnect_thread.start()

    def _reconnect(self) -> None:
        try:
            client = self._redis_factory()
        except Exception:  # a background thread must never die silently mid-outage
            logger.exception("Redis reconnect failed")
            return
        if client is not None:
            self.redis_client = client

    def hash_password(self, password: str) -> str:
        return self._hasher.hash(password)

    def verify_password(self, password: str, password_hash: str) -> bool:
        try:
            return self._hasher.verify(password_hash, password)
        except VerificationError:
            return False

    def create_access_token(self, user_id: str, tenant_id: str, role: str) -> str:
        now = int(time.time())
        claims = {
            "sub": user_id,
            "tenant_id": tenant_id,
            "role": role,
            "iat": now,
            "exp": now + ACCESS_TOKEN_TTL_SECONDS,
            "jti": uuid.uuid4().hex,
        }
        if self._private_key_pem is None:
            raise RuntimeError(
                "verify-only AuthManager: no GUARDIAN_JWT private key is configured in this service"
            )
        return jwt.encode(claims, self._private_key_pem, algorithm="RS256")

    def create_refresh_token(self, user_id: str) -> str:
        token = secrets.token_hex(32)
        key = _refresh_token_key(token)
        client = self._redis()
        if client is not None:
            client.set(key, user_id, ex=REFRESH_TOKEN_TTL_SECONDS)
        else:
            self._local_refresh_tokens[key] = user_id
        return token

    def verify_access_token(self, token: str) -> Dict[str, Any]:
        claims = jwt.decode(
            token,
            self._public_key_pem,
            algorithms=["RS256"],
            options={"require": list(REQUIRED_CLAIMS)},
        )
        if self._is_access_token_revoked(claims["jti"]):
            raise jwt.InvalidTokenError("Access token has been revoked")
        return claims

    def revoke_refresh_token(self, refresh_token: str) -> bool:
        key = _refresh_token_key(refresh_token)
        client = self._redis()
        if client is not None:
            return bool(client.delete(key))
        return self._local_refresh_tokens.pop(key, None) is not None

    def resolve_refresh_token(self, refresh_token: str) -> Optional[str]:
        """The user_id a still-valid (unexpired, unrevoked) refresh token
        maps to, or None — what /auth/refresh needs to mint a new access
        token without re-authenticating the password."""
        key = _refresh_token_key(refresh_token)
        client = self._redis()
        if client is not None:
            value = client.get(key)
            if value is None:
                return None
            return value.decode() if isinstance(value, bytes) else value
        return self._local_refresh_tokens.get(key)

    def blacklist_access_token(self, jti: str, ttl_seconds: int) -> None:
        """Marks one already-issued access token's jti as revoked until
        its own expiry — what /auth/revoke calls with the caller's
        current access token's jti and remaining lifetime."""
        client = self._redis()
        if client is not None:
            client.set(f"revoked_tokens:{jti}", "1", ex=max(ttl_seconds, 1))
        else:
            self._local_revoked_jtis.add(jti)

    def _is_access_token_revoked(self, jti: str) -> bool:
        client = self._redis()
        if client is not None:
            return bool(client.exists(f"revoked_tokens:{jti}"))
        return jti in self._local_revoked_jtis
