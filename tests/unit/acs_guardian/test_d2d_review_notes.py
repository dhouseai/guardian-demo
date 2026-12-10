# component: acs_guardian_test_suite
# role: acs_d2d_review_notes_tests
# consumes: guardian/acs_guardian (store, store_layout, policy_file)
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only)

"""The final D-1d review's notes that D-2d fixed (R-36): the Windows path
length counts UTF-16 units (note 6); a store file whose tenant id fails the
fixed check is named as that, not under the pattern (note 8); a read error
on the policy file is a PolicyFileError (note 9)."""

import json
import re
from pathlib import Path

import pytest

from guardian.acs_guardian import policy_file, store_layout
from guardian.acs_guardian.policy_file import FORMAT, PolicyFileError, load_policy_file
from guardian.acs_guardian.store import ChainStore, StoreError, tenant_file_name
from guardian.acs_guardian.store_layout import LONGEST_NAME

ANYTHING = re.compile(r".*", re.DOTALL)
OPENED = "2026-11-09T00:00:00Z"
ROOM = 259 - 1 - LONGEST_NAME


# ----------------------------------------------------- note 6: UTF-16 units
@pytest.mark.parametrize(("first", "refused"), [("d", False), ("é", False), ("😀", True)])
def test_the_windows_length_counts_utf16_units(monkeypatch, first, refused):
    """Each path is ROOM code points; only the non-BMP one is ROOM + 1 units."""
    monkeypatch.setattr(store_layout, "ON_WINDOWS", True)
    monkeypatch.setattr(store_layout, "long_paths_enabled", lambda: False)
    directory = Path("/" + first + "d" * (ROOM - 2))
    assert len(str(directory)) == ROOM
    problem = store_layout.path_length_problem(directory)
    assert (problem is not None) == refused


# ----------------------------------------- note 8: the fixed check, named apart
def test_a_tenant_id_the_fixed_check_refuses_is_named_as_that(tmp_path):
    root = tmp_path / "s"
    store = ChainStore(root, tenant_id_pattern=ANYTHING)
    store.open_session("acme.eu", "s-1", "hk-0000000000000000", OPENED)
    store.close()
    unsafe = tenant_file_name("a..b")  # a valid file name, but ".." fails safe_tenant_id
    (root / unsafe).write_bytes(b"")
    with pytest.raises(StoreError) as refused:
        ChainStore(root).terminate_open_sessions(OPENED)
    message = str(refused.value)
    assert f"a tenant id the fixed check refuses: {unsafe}" in message
    assert f"a tenant --tenant-id-pattern refuses: {tenant_file_name('acme.eu')})" in message
    assert message.count(unsafe) == 1


# ----------------------------------------------- note 9: a read error is wrapped
def test_a_policy_read_error_is_a_policy_file_error(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"format": FORMAT, "allowed_models": None, "banned_models": []}),
                    encoding="utf-8")
    real_open = open

    class FailingRead:
        def __init__(self, descriptor, mode):
            self._handle = real_open(descriptor, mode)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self._handle.close()

        def read(self):
            raise OSError(5, "Input/output error")

    monkeypatch.setattr(policy_file, "open", FailingRead, raising=False)
    with pytest.raises(PolicyFileError, match="the policy file can't be read"):
        load_policy_file(path, check_permissions=False)
