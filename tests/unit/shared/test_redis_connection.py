# component: shared_test_suite
# role: redis_connection_factory_verification_gate
# consumes: guardian/shared/redis_connection.py
# produces: pytest_results
# db_role: none

"""Covers HERA-REM-001-SUB-2's Redis connection factory: real redis-py
client construction that degrades to None (never raises) when no server
is actually reachable at the configured URL."""

from guardian.shared.redis_connection import get_redis_client


class TestRedisConnectionFactory:
    def test_returns_none_when_no_server_is_reachable_at_the_url(self):
        """This repo's dev environment has no live Redis server, so the
        default URL must degrade to None rather than raising — the exact
        contract every VRAM-gated module's redis_client=None path relies
        on."""
        client = get_redis_client(url="redis://127.0.0.1:1/0")

        assert client is None

    def test_never_raises_for_an_unreachable_host(self):
        """A caller must never see a raw redis ConnectionError/TimeoutError
        out of this factory — that would crash gateway startup in every
        environment without a live Redis server."""
        try:
            get_redis_client(url="redis://this-host-does-not-exist.invalid:6379/0")
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(
                f"get_redis_client raised {exc!r} instead of degrading to None"
            ) from exc
