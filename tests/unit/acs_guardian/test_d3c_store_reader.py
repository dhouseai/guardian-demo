# component: acs_guardian_test_suite
# role: d3c_read_only_store_open_tests
# consumes: guardian/acs_guardian (store_reader, store_layout, chain_verify, __main__),
#           guardian/browser (to make a chain to read)
# produces: pytest_results
# db_role: sqlite_read_only (tmp stores only)

"""D-3c, note 7: `agbom` and `verify-chain` open an existing store read-only.
The opener refuses a missing folder, a folder without its `store-layout` file
and a tenant with no file, creating nothing; a real chain reads back and
verifies, live or after the Guardian closed, and the Guardian opens the
store again afterwards."""

import hashlib
import json

import pytest

from guardian.acs_guardian import __main__ as guardian_main
from guardian.acs_guardian.chain_verify import verify_session_chain
from guardian.acs_guardian.store import StoreError
from guardian.acs_guardian.store_layout import LAYOUT_FILE, tenant_file_name
from guardian.acs_guardian.store_reader import StoreReader
from guardian.browser import build_browser_guardian, run_sequence
from tests.unit.browser.test_d3b_browser_mode import DEMO, QUERY, TENANT, ask, send, sequence

TENANT_FILE = tenant_file_name(TENANT)
STORE_FILES = {LAYOUT_FILE, TENANT_FILE, f"{TENANT_FILE}-wal", f"{TENANT_FILE}-shm"}


def tree(root) -> list:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_once(guardian) -> tuple:
    run = run_sequence(guardian, sequence(ask(), send("me@example.com", QUERY)))
    assert all(r["outcome"] == "decision" for r in run["results"])
    heads = [r["chain_hash"] for r in run["results"] if r.get("chain_hash")]
    return run["session_id"], heads[-1]


@pytest.fixture
def chain(tmp_path):
    """A store with one session in it, the Guardian closed: (folder, session, head)."""
    store_dir = tmp_path / "store"
    guardian = build_browser_guardian(DEMO, store_dir=store_dir)
    session_id, head = run_once(guardian)
    guardian.store.close()
    return store_dir, session_id, head


def test_a_closed_store_reads_back_verifies_and_isnt_written(chain):
    store_dir, session_id, head = chain
    before = digest(store_dir / TENANT_FILE)
    reader = StoreReader(store_dir)
    result = verify_session_chain(reader, TENANT, session_id)
    assert reader.session(TENANT, session_id)["agbom"] is not None
    reader.close()
    assert result["ok"] and result["head"] == head and result["status"] == "sealed"
    assert digest(store_dir / TENANT_FILE) == before
    assert set(tree(store_dir)) <= STORE_FILES  # SQLite's own -wal/-shm at most


def test_a_live_store_is_read_with_its_latest_appends(tmp_path):
    guardian = build_browser_guardian(DEMO, store_dir=tmp_path / "store")
    session_id, head = run_once(guardian)  # the Guardian stays open: the WAL holds them
    reader = StoreReader(tmp_path / "store")
    try:
        result = verify_session_chain(reader, TENANT, session_id)
    finally:
        reader.close()
        guardian.store.close()
    assert result["ok"] and result["head"] == head


def test_the_guardian_opens_a_store_again_after_a_reader(chain):
    store_dir, first, head = chain
    reader = StoreReader(store_dir)
    assert verify_session_chain(reader, TENANT, first)["ok"]
    reader.close()
    guardian = build_browser_guardian(DEMO, store_dir=store_dir)  # -wal/-shm may be left
    second, _ = run_once(guardian)
    guardian.store.close()
    reader = StoreReader(store_dir)
    try:
        assert verify_session_chain(reader, TENANT, first)["head"] == head
        assert verify_session_chain(reader, TENANT, second)["ok"]
    finally:
        reader.close()


def no_folder(root):
    return root / "missing"


def empty_folder(root):
    (root / "empty").mkdir()
    return root / "empty"


def other_layout(root):
    (root / "other").mkdir()
    (root / "other" / LAYOUT_FILE).write_text("tenant files: tenant-<id>.sqlite3\n", "utf-8")
    return root / "other"


@pytest.mark.parametrize("make, message", [
    (no_folder, "no store folder"),
    (empty_folder, f"has no {LAYOUT_FILE} file"),
    (other_layout, "names a layout this Guardian doesn't know"),
])
def test_what_isnt_a_store_is_refused_and_nothing_is_created(tmp_path, make, message):
    root = make(tmp_path)
    before = tree(tmp_path)
    with pytest.raises(StoreError, match=message):
        StoreReader(root)
    assert tree(tmp_path) == before


def test_a_relative_path_is_refused():
    with pytest.raises(StoreError, match="must be absolute"):
        StoreReader("relative-store")


@pytest.mark.parametrize("tenant, message", [
    ("tenant-other", "no file for that tenant"),
    ("acme.eu", "invalid tenant id"),
])
def test_a_tenant_without_a_file_is_refused_and_none_is_created(chain, tenant, message):
    store_dir, session_id, _ = chain
    before = tree(store_dir)
    reader = StoreReader(store_dir)
    with pytest.raises(StoreError, match=message):
        reader.session(tenant, session_id)
    reader.close()
    assert tree(store_dir) == before


@pytest.mark.parametrize("command", ["agbom", "verify-chain"])
def test_the_cli_refuses_a_mistyped_store_with_exit_2(tmp_path, capsys, command, chain):
    store_dir, session_id, _ = chain
    for store, tenant in ((tmp_path / "stor", TENANT), (store_dir, "tenant-other")):
        before = tree(tmp_path)
        args = [command, "--store", str(store), "--tenant", tenant, "--session", session_id]
        assert guardian_main.main(args) == 2
        assert capsys.readouterr().err.startswith(f"acs_guardian: refusing to {command}: ")
        assert tree(tmp_path) == before


def test_verify_chain_on_the_cli_reads_a_real_store(chain, capsys):
    store_dir, session_id, head = chain
    args = ["verify-chain", "--store", str(store_dir), "--tenant", TENANT, "--session", session_id]
    assert guardian_main.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["head"] == head
