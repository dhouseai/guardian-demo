# component: query_api_test_suite
# role: rate_limiter_and_state_file_test_isolation
# consumes: guardian/query_api/service.py, guardian/shared/query_api_state.py,
#           guardian/query_api/write_auth.py
# produces: pytest_fixtures
# db_role: none

import pytest

from guardian.query_api import service
from guardian.query_api.write_auth import require_caller
from guardian.shared import query_api_state

# A verified consumer's claims, for the override below (synthetic).
INGEST_CALLER = {"sub": "user-ingest", "tenant_id": "tenant-ingest", "role": "USER_ROLE_CONSUMER"}


@pytest.fixture(autouse=True)
def verified_ingest_caller():
    """P4-SEC F04: /ingest needs a verified access token. This directory's
    /ingest tests check ingestion (validation, state, the broker, rate
    limiting), not authentication, so they run as a verified caller through
    a dependency override. test_p4_sec_f04_write_auth.py removes it and
    tests the real dependency with real tokens."""
    service.app.dependency_overrides[require_caller] = lambda: INGEST_CALLER
    yield
    service.app.dependency_overrides.pop(require_caller, None)


@pytest.fixture(autouse=True)
def isolated_state_paths(tmp_path, monkeypatch):
    """Redirects STATE_FILE/TEMP_STATE_FILE (defined in
    query_api_state.py, where load_state/save_state/check_state_accessible
    actually do their own global lookup — HERA-REM-002-SUB-3 moved them
    out of service.py, so patching the service.py re-export would not
    reach that lookup) to an isolated tmp_path for every test in this
    directory.

    Before this fixture existed, five separate test files each hand-rolled
    their own "write memory/long_term/state.json, os.remove it at
    teardown" fixture. None of them backed up and restored whatever the
    real file already contained first, so any full-suite run silently
    discarded that file's real content and left it missing on disk —
    autouse here means no test in this directory can do that again, by
    construction, regardless of whether an individual test file remembers
    to ask for isolation itself."""
    state_file = tmp_path / "state.json"
    temp_state_file = tmp_path / "state.json.tmp"
    monkeypatch.setattr(query_api_state, "STATE_FILE", state_file)
    monkeypatch.setattr(query_api_state, "TEMP_STATE_FILE", temp_state_file)
    return state_file, temp_state_file


@pytest.fixture(autouse=True)
def reset_rate_limiter_between_tests():
    """`_rate_windows` is a module-level dict shared for the entire
    pytest process. Without clearing it before every test, running
    this whole directory together lets earlier tests' /ingest calls
    (most of which reuse the literal client_id "test_client") push
    later tests over RATE_LIMIT_MAX before those later tests even run,
    producing spurious 429s that have nothing to do with what each
    test is actually trying to verify. This does not change
    RATE_LIMIT_MAX/RATE_LIMIT_WINDOW or the limiter's own logic at
    all — it only guarantees every test starts with an empty rate
    history."""
    service._rate_windows.clear()
    yield
    service._rate_windows.clear()


@pytest.fixture(autouse=True)
def no_model_host_from_the_shell(monkeypatch):
    """Phase 4 P4-1: an authenticated /query/stream turn adds the governed
    worker hop whenever GUARDIAN_MODEL_HOST_URL is set, read on each turn. A
    developer's shell that sets it (per the model-host runbook) would send
    this directory's tests to that real host. Every test here starts with
    it unset; a test that wants a host sets it itself (monkeypatch.setenv).
    Anonymous turns never reach a host,
    so the pipeline tests outside this directory don't need this."""
    monkeypatch.delenv("GUARDIAN_MODEL_HOST_URL", raising=False)
