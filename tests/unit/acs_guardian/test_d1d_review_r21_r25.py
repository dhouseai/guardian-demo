# component: acs_guardian_test_suite
# role: acs_d1d_second_review_fixes_tests
# consumes: guardian/acs_guardian (store, store_layout, trace, policy_file, assembly, __main__)
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only)

"""The D-1d second review, as the owner decided it: the store's layout file
(R-21), every folder above the policy file and the open file itself (R-22),
the trace checked at each write (R-23), the Windows path length (R-24) and
every refused store file named at once (R-25). The R-22 folder cases are in
test_p4_q10_guardian_isolation.py beside R-19's."""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from guardian.acs_guardian import __main__ as guardian_main
from guardian.acs_guardian import policy_file, store_layout
from guardian.acs_guardian.assembly import DeploymentConfig
from guardian.acs_guardian.policy_file import FORMAT, PolicyFileError, load_policy_file
from guardian.acs_guardian.store import ChainStore, StoreError, tenant_file_name
from guardian.acs_guardian.store_layout import LAYOUT, LAYOUT_FILE, LONGEST_NAME
from guardian.acs_guardian.trace import TraceSink
from guardian.shared.acs.keyring import REPO_ROOT

ANYTHING = re.compile(r".*", re.DOTALL)
OPENED = "2026-11-04T00:00:00Z"
POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks")


# ------------------------------------------------------------- R-21 the layout file
def test_a_new_store_gets_its_layout_file(tmp_path):
    root = tmp_path / "s"
    ChainStore(root).close()
    assert (root / LAYOUT_FILE).read_text("utf-8") == LAYOUT
    store = ChainStore(root)  # and opens again
    store.open_session("acme", "s-1", "hk-0000000000000000", OPENED)
    store.close()


@pytest.mark.parametrize("name", ["tenant-3132.sqlite3", "tenant-tenant-f16.sqlite3"])
def test_a_store_from_before_hex_names_is_refused(tmp_path, capsys, name):
    """tenant-3132 was tenant "3132"'s file; read as hex it would be tenant "12"'s."""
    root = tmp_path / "s"
    root.mkdir()
    (root / name).write_bytes(b"")
    with pytest.raises(StoreError, match=f"no {LAYOUT_FILE} file"):
        ChainStore(root)
    for command in ("agbom", "verify-chain"):
        args = [command, "--store", str(root), "--tenant", "12", "--session", "s-1"]
        assert guardian_main.main(args) == 2
        assert f"no {LAYOUT_FILE} file" in capsys.readouterr().err
    assert [path.name for path in root.iterdir()] == [name]  # nothing created beside it


def test_a_layout_file_naming_another_layout_is_refused(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    (root / LAYOUT_FILE).write_text("tenant files: tenant-<id>.sqlite3\n", encoding="utf-8")
    with pytest.raises(StoreError, match="names a layout this Guardian doesn't know"):
        ChainStore(root)


def test_the_layout_file_is_written_whole_and_an_empty_one_counts_as_missing(tmp_path):
    """Final review: a temporary file, synced and renamed; never a partial one."""
    root = tmp_path / "s"
    root.mkdir()
    (root / LAYOUT_FILE).write_bytes(b"")  # as a crash could have left it
    ChainStore(root).close()
    assert sorted(path.name for path in root.iterdir()) == [LAYOUT_FILE]
    assert (root / LAYOUT_FILE).read_text("utf-8") == LAYOUT
    (root / LAYOUT_FILE).write_bytes(b"")
    (root / tenant_file_name("acme")).write_bytes(b"")
    with pytest.raises(StoreError, match=f"before {LAYOUT_FILE} files existed"):
        ChainStore(root)  # tenant files and no usable layout file: still refused


# ------------------------------------------------- R-25 every refused file at once
def test_startup_names_every_store_file_it_cant_accept(tmp_path):
    root = tmp_path / "s"
    store = ChainStore(root, tenant_id_pattern=ANYTHING)
    for tenant in ("acme.eu", "beta.eu"):
        store.open_session(tenant, "s-1", "hk-0000000000000000", OPENED)
    store.close()
    (root / "tenant-acme.sqlite3").write_bytes(b"")
    with pytest.raises(StoreError) as refused:
        ChainStore(root).terminate_open_sessions(OPENED)
    message = str(refused.value)
    assert "not a store file name: tenant-acme.sqlite3" in message
    assert (f"a tenant --tenant-id-pattern refuses: {tenant_file_name('acme.eu')}, "
            f"{tenant_file_name('beta.eu')}") in message


# ----------------------------------------------------- R-24 the Windows path length
def test_a_store_path_too_long_for_windows_is_refused(tmp_path, monkeypatch):
    room = 259 - 1 - LONGEST_NAME
    deep = tmp_path / ("d" * room)
    monkeypatch.setattr(store_layout, "ON_WINDOWS", True)
    monkeypatch.setattr(store_layout, "long_paths_enabled", lambda: False)
    with pytest.raises(StoreError, match=f"longer than {room} characters"):
        ChainStore(deep)
    assert not deep.exists()
    monkeypatch.setattr(store_layout, "long_paths_enabled", lambda: True)
    ChainStore(deep).close()
    assert LONGEST_NAME == 151  # with -journal, longer than -wal


# ------------------------------------------------------- R-23 the trace at each write
def test_a_relative_trace_path_is_refused(tmp_path):
    with pytest.raises(ValueError, match="trace file path must be absolute"):
        DeploymentConfig(store_dir=tmp_path / "s", keyring_path=tmp_path / "k",
                         trace_path=Path("trace.jsonl"), timeout_default_ms=2000)
    with pytest.raises(ValueError, match="trace file path must be absolute"):
        TraceSink("trace.jsonl")


def test_the_trace_is_checked_again_before_each_write(tmp_path):
    trace = tmp_path / "trace.jsonl"
    sink = TraceSink(trace, forbidden_dirs=(REPO_ROOT,))
    sink.emit([{"n": 1}])
    assert sink.flush() and sink.stats()["emitted"] == 1
    sink._forbidden = (REPO_ROOT, tmp_path)  # as if the path now led somewhere forbidden
    sink.emit([{"n": 2}])
    assert sink.flush() and sink.stats() == {"emitted": 1, "dropped": 0, "failed": 1}
    assert trace.read_text("utf-8").splitlines() == ['{"n": 1}']


@POSIX_ONLY
def test_a_trace_symlink_repointed_into_a_forbidden_directory_writes_nothing(tmp_path):
    extra, out = tmp_path / "private", tmp_path / "out"
    extra.mkdir()
    out.mkdir()
    link = tmp_path / "trace.jsonl"
    link.symlink_to(out / "t.jsonl")
    sink = TraceSink(link, forbidden_dirs=(REPO_ROOT, extra))
    sink.emit([{"n": 1}])
    assert sink.flush() and sink.stats()["emitted"] == 1
    link.unlink()
    link.symlink_to(extra / "t.jsonl")
    sink.emit([{"n": 2}])
    assert sink.flush() and sink.stats()["failed"] == 1
    assert not (extra / "t.jsonl").exists()


# ------------------------------------------- R-22 the opened file, and symlinked paths
ME, ROOT = 1000, 0
GOOD_FOLDER = SimpleNamespace(st_mode=0o040755, st_uid=ROOT)


def _policy(folder: Path) -> Path:
    path = folder / "policy.json"
    path.write_text(json.dumps({"format": FORMAT, "allowed_models": None, "banned_models": []}),
                    encoding="utf-8")
    return path


def _as_posix(monkeypatch, stat, fstat=None):
    real_fstat = os.fstat
    monkeypatch.setattr(policy_file, "os", SimpleNamespace(**{
        **vars(os), "name": "posix", "geteuid": lambda: ME, "stat": stat,
        "fstat": fstat or (lambda descriptor: SimpleNamespace(
            st_mode=0o100640, st_uid=ROOT, st_size=real_fstat(descriptor).st_size))}))


def test_the_opened_file_is_checked_again(tmp_path, monkeypatch):
    """Whatever the path's stat said, the file actually opened must pass too."""
    path = _policy(tmp_path)

    def stat(target):
        if Path(target) == path.resolve():
            return SimpleNamespace(st_mode=0o100640, st_uid=ROOT)
        return GOOD_FOLDER
    _as_posix(monkeypatch, stat)
    assert load_policy_file(path, check_permissions=True).allowed_model_digests is None
    _as_posix(monkeypatch, stat, fstat=lambda descriptor: SimpleNamespace(
        st_mode=0o100666, st_uid=ROOT))
    with pytest.raises(PolicyFileError, match="the policy file is writable by its group"):
        load_policy_file(path, check_permissions=True)


@POSIX_ONLY
@pytest.mark.parametrize("hops", [1, 2])
def test_each_folder_on_the_way_through_a_symlink_is_checked(tmp_path, monkeypatch, hops):
    """R-22: whoever can write the folder holding a link can repoint it."""
    real, links, hop = tmp_path / "real", tmp_path / "links", tmp_path / "hop"
    for folder in (real, links, hop):
        folder.mkdir()
    policy = _policy(real)
    (hop / "policy.json").symlink_to(policy)
    given = links / "policy.json"
    given.symlink_to(policy if hops == 1 else hop / "policy.json")
    bad = links if hops == 1 else hop

    def stat(target):
        if Path(target) == policy:
            return SimpleNamespace(st_mode=0o100640, st_uid=ROOT)
        return SimpleNamespace(st_mode=0o040777, st_uid=ROOT) if Path(target) == bad \
            else GOOD_FOLDER
    _as_posix(monkeypatch, stat)
    with pytest.raises(PolicyFileError, match=re.escape(f"({bad}) is writable")):
        load_policy_file(given, check_permissions=True)


@POSIX_ONLY
def test_a_chain_of_links_through_links_is_refused_quickly(tmp_path):
    """Final review: each x<n> points through x<n-1> twice, so a depth-only cap
    would follow 2**n links; the cap counts every link followed."""
    import time

    real = tmp_path / "real"
    real.mkdir()
    # Under umask 0002 (a Codespace) the file would be group-writable and refused first.
    _policy(real).chmod(0o644)
    (tmp_path / "x0").symlink_to(".")
    for n in range(1, 30):
        (tmp_path / f"x{n}").symlink_to(f"x{n - 1}/x{n - 1}")
    given = tmp_path / "x29" / "real" / "policy.json"
    started = time.monotonic()
    with pytest.raises(PolicyFileError, match="too many symlinks"):
        load_policy_file(given, check_permissions=True)
    assert time.monotonic() - started < 5
