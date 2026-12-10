# component: p4_security_test_suite
# role: acs_q10_guardian_own_os_user_tests
# consumes: guardian/shared/acs/keyring.py, guardian/shared/acs/keygen.py,
#           guardian/acs_guardian/policy_file.py,
#           guardian/acs_guardian/__main__.py, guardian/shared/acs_client (config, guard)
# produces: pytest_results
# db_role: none (tmp files only)

"""Q10 (R-1 carried requirement 2): the Guardian as its own OS user, guardian-acs.
Offline: the keyring shared through one group (mode 0640 at most, the
Guardian's user the owner, query_api's a reader), keygen keeping a shared
keyring shared, the root-owned policy file, the Guardian's and the client's
settings. POSIX ownership is simulated where the test runs on Windows. The
installer's cases (start step, sudoers rule, wsl.conf edit, payload and
identity check) tested the installer, which isn't in this repository."""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from guardian.acs_guardian import __main__ as guardian_main
from guardian.acs_guardian import assembly
from guardian.acs_guardian.policy_file import FORMAT, PolicyFileError, load_policy_file
from guardian.shared.acs import keygen, keyring
from guardian.shared.acs.keygen import init_keyring
from guardian.shared.acs.keyring import FORBIDDEN_DIRS, Keyring, KeyringError
from guardian.shared.acs_client.config import load_client_config
from guardian.shared.acs_client.errors import GuardConfigError

REPO = Path(__file__).resolve().parents[3]

ME, GUARDIAN_ACS, ROOT = 1000, 997, 0
GROUP_GID, OTHER_GID = 996, 1000
NAMES = {"users": {"guardian-acs": GUARDIAN_ACS}, "groups": {"guardian-acs-key": GROUP_GID}}
DIGEST = "a" * 64


# --- the keyring, shared through one group ---------------------------------------------------


@pytest.fixture
def posix(monkeypatch):
    """keyring.py as on POSIX, with this process uid ME and the file's stat simulated."""
    state = {"mode": 0o100600, "uid": ME, "gid": OTHER_GID}
    real_stat = os.stat

    def fake_stat(path):
        info = real_stat(path)
        return SimpleNamespace(
            st_mode=state["mode"],
            st_uid=state["uid"],
            st_gid=state["gid"],
            st_dev=info.st_dev,
            st_ino=info.st_ino,
            st_size=info.st_size,
            st_mtime_ns=info.st_mtime_ns,
        )

    monkeypatch.setattr(
        keyring, "os", SimpleNamespace(name="posix", stat=fake_stat, geteuid=lambda: ME)
    )
    monkeypatch.setattr(keyring, "_uid_of", lambda name: NAMES["users"][name])
    monkeypatch.setattr(keyring, "_gid_of", lambda name: NAMES["groups"][name])
    return state


@pytest.fixture
def ring(tmp_path):
    path = tmp_path / "keyring.json"
    init_keyring(path)
    return path


def _open(path, **kwargs):
    return Keyring(path, check_permissions=True, **kwargs).active()


def test_an_unshared_keyring_keeps_the_old_rule(posix, ring):
    assert _open(ring)[0].startswith("hk-")
    posix["mode"] = 0o100640
    with pytest.raises(KeyringError, match="group or others"):
        _open(ring)
    posix.update(mode=0o100600, uid=GUARDIAN_ACS)
    with pytest.raises(KeyringError, match="expected user"):
        _open(ring)


def test_the_guardian_reads_its_shared_keyring(posix, ring):
    """As guardian-acs: its own file, group guardian-acs-key, 0640."""
    posix.update(mode=0o100640, uid=ME, gid=GROUP_GID)
    assert _open(ring, shared_group="guardian-acs-key")[0].startswith("hk-")


def test_query_api_reads_the_guardians_keyring_through_the_group(posix, ring):
    posix.update(mode=0o100640, uid=GUARDIAN_ACS, gid=GROUP_GID)
    assert _open(ring, shared_group="guardian-acs-key", owner="guardian-acs")[0].startswith("hk-")


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"mode": 0o100660}, "writable by its group"),
        ({"mode": 0o100644}, "open to others"),
        ({"mode": 0o100641}, "open to others"),
        ({"gid": OTHER_GID}, "shared group"),
        ({"uid": ME}, "expected user"),  # query_api's own file isn't the Guardian's
    ],
)
def test_a_shared_keyring_is_refused_unless_exactly_shared(posix, ring, change, reason):
    posix.update(mode=0o100640, uid=GUARDIAN_ACS, gid=GROUP_GID)
    posix.update(change)
    with pytest.raises(KeyringError, match=reason):
        _open(ring, shared_group="guardian-acs-key", owner="guardian-acs")


def test_sharing_needs_a_group_and_names_that_exist(posix, ring):
    with pytest.raises(KeyringError, match="shared through a group"):
        Keyring(ring, owner="guardian-acs")
    with pytest.raises(KeyringError, match="doesn't exist"):
        Keyring(ring, check_permissions=True, shared_group="nobody-group")


# --- keygen keeps a shared keyring shared --------------------------------------------------


def test_a_rotation_keeps_the_shared_group_and_mode(tmp_path, monkeypatch):
    shared = []
    monkeypatch.setattr(keygen, "_shared_group", lambda path, group_read: GROUP_GID)
    monkeypatch.setattr(keygen, "_share", lambda descriptor, gid: shared.append(gid))
    path = tmp_path / "keyring.json"
    init_keyring(path, group_read=True)
    keygen.rotate_keyring(path)
    assert shared == [GROUP_GID, GROUP_GID]


def test_which_group_a_new_keyring_file_gets(tmp_path, monkeypatch):
    path = tmp_path / "keyring.json"
    path.write_text("{}")
    files = {path: (0o100640, GROUP_GID), tmp_path: (0o040750, 555)}

    def fake_stat(target):
        if Path(target) not in files:
            raise FileNotFoundError(target)
        mode, gid = files[Path(target)]
        return SimpleNamespace(st_mode=mode, st_gid=gid)

    monkeypatch.setattr(keygen, "os", SimpleNamespace(name="posix", stat=fake_stat))
    assert keygen._shared_group(path, False) == GROUP_GID  # an existing shared file stays shared
    files[path] = (0o100600, GROUP_GID)
    assert keygen._shared_group(path, False) is None  # an unshared one stays 0600
    del files[path]
    assert keygen._shared_group(path, True) == 555  # init --group-read: the directory's group
    assert keygen._shared_group(path, False) is None


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_a_real_group_read_keyring_is_0640_after_init_and_rotation(tmp_path):
    path = tmp_path / "keyring.json"
    init_keyring(path, group_read=True)
    assert path.stat().st_mode & 0o777 == 0o640
    keygen.rotate_keyring(path)
    assert path.stat().st_mode & 0o777 == 0o640


def test_group_read_is_for_init_only(tmp_path):
    with pytest.raises(SystemExit):
        keygen.main(["rotate", str(tmp_path / "k.json"), "--group-read"])


# --- the policy file ------------------------------------------------------------------------


def _policy_os(stat):
    """policy_file.py's os as on POSIX: this process uid ME, each stat simulated,
    the opened file's fstat the policy file's stat."""
    return SimpleNamespace(**{**vars(os), "name": "posix", "geteuid": lambda: ME, "stat": stat,
                              "fstat": lambda descriptor: stat(_policy.path)})


def _policy(tmp_path, **document):
    path = tmp_path / "policy.json"
    body = {"format": FORMAT, "allowed_models": None, "banned_models": [], **document}
    path.write_text(json.dumps(body), encoding="utf-8")
    _policy.path = path.resolve()
    return path


def test_the_policy_file_gives_the_bundles_model_lists(tmp_path):
    bundle = load_policy_file(_policy(tmp_path, banned_models=[DIGEST]), check_permissions=False)
    assert bundle.banned_model_digests == {DIGEST} and bundle.allowed_model_digests is None
    bundle = load_policy_file(_policy(tmp_path, allowed_models=[]), check_permissions=False)
    assert bundle.allowed_model_digests == frozenset()  # [] allows none


@pytest.mark.parametrize(
    "document, reason",
    [
        ({"banned_models": ["A" * 64]}, "lowercase hex"),
        ({"banned_models": [DIGEST, DIGEST]}, "repeats"),
        ({"allowed_models": "all"}, "lowercase hex"),
        ({"extra": 1}, "exactly"),
        ({"format": "v0"}, "exactly"),
    ],
)
def test_a_malformed_policy_file_is_refused(tmp_path, document, reason):
    with pytest.raises(PolicyFileError, match=reason):
        load_policy_file(_policy(tmp_path, **document), check_permissions=False)


def test_a_policy_file_in_the_repository_or_relative_is_refused(tmp_path):
    with pytest.raises(PolicyFileError, match="outside the repository"):
        load_policy_file(REPO / "pyproject.toml", check_permissions=False)
    with pytest.raises(PolicyFileError, match="absolute"):
        load_policy_file("policy.json")
    with pytest.raises(PolicyFileError, match="regular file"):
        load_policy_file(tmp_path, check_permissions=False)


@pytest.mark.parametrize(
    "mode, uid, reason",
    [
        (0o100640, ROOT, None),  # the install's: root:guardian-acs-key 0640
        (0o100600, ME, None),  # the Guardian user's own
        (0o100660, ROOT, "writable by its group"),
        (0o100646, ROOT, "writable by its group or others"),
        (0o100644, 1234, "neither root nor this user"),  # e.g. query_api's user
    ],
)
def test_query_apis_user_can_never_have_written_the_policy(
    tmp_path, monkeypatch, mode, uid, reason
):
    from guardian.acs_guardian import policy_file

    path = _policy(tmp_path)
    monkeypatch.setattr(
        policy_file, "os", _policy_os(lambda p: SimpleNamespace(st_mode=mode, st_uid=uid))
    )
    if reason is None:
        assert load_policy_file(path, check_permissions=True).allowed_model_digests is None
    else:
        with pytest.raises(PolicyFileError, match=reason):
            load_policy_file(path, check_permissions=True)


@pytest.mark.parametrize(
    "which, folder_mode, folder_uid, reason",
    [
        ("parent", 0o040755, ROOT, None),
        ("parent", 0o040700, ME, None),
        ("parent", 0o040775, ROOT, "writable by its group or others"),
        ("parent", 0o041777, ROOT, "writable by its group or others"),  # sticky, like /tmp
        ("parent", 0o040755, 1234, "owned by neither root nor this user"),
        ("grandparent", 0o040777, ROOT, "writable by its group or others"),  # R-22
        ("anchor", 0o040757, ROOT, "writable by its group or others"),
    ],
)
def test_every_folder_above_the_policy_file_is_checked(
    tmp_path, monkeypatch, which, folder_mode, folder_uid, reason
):
    """R-19, R-22: whoever can write any folder above it can swap the file in."""
    from guardian.acs_guardian import policy_file

    path = _policy(tmp_path).resolve()
    folders = set(path.parents)
    target = {"parent": path.parent, "grandparent": path.parent.parent,
              "anchor": Path(path.anchor)}[which]
    seen = set()

    def fake_stat(where):
        where = Path(where)
        if where == path:
            return SimpleNamespace(st_mode=0o100640, st_uid=ROOT)
        assert where in folders, where  # only the folders above the file
        seen.add(where)
        if where == target:
            return SimpleNamespace(st_mode=folder_mode, st_uid=folder_uid)
        return SimpleNamespace(st_mode=0o040755, st_uid=ROOT)

    monkeypatch.setattr(policy_file, "os", _policy_os(fake_stat))
    if reason is None:
        assert load_policy_file(path, check_permissions=True).allowed_model_digests is None
        assert seen == folders
    else:
        named = re.escape(f"a folder above the policy file ({target}) is {reason}")
        with pytest.raises(PolicyFileError, match=named):
            load_policy_file(path, check_permissions=True)


# --- the Guardian's and the client's settings ------------------------------------------------


def _serve(tmp_path, monkeypatch, *extra):
    seen = {}

    def capture(deployment):
        seen["deployment"] = deployment
        raise ValueError("captured")

    monkeypatch.setattr(guardian_main, "build_guardian", capture)
    code = guardian_main.main(
        [
            "serve",
            "--store",
            str(tmp_path / "s"),
            "--keyring",
            str(tmp_path / "k.json"),
            "--trace",
            str(tmp_path / "t"),
            *extra,
        ]
    )
    return code, seen.get("deployment")


def test_serve_takes_its_policy_file_and_keyring_group(tmp_path, monkeypatch):
    policy = _policy(tmp_path, banned_models=[DIGEST])
    monkeypatch.setattr(
        guardian_main,
        "load_policy_file",
        lambda path, **kwargs: load_policy_file(path, check_permissions=False, **kwargs),
    )
    code, deployment = _serve(
        tmp_path, monkeypatch, "--policy", str(policy), "--keyring-group", "guardian-acs-key"
    )
    assert code == 2 and deployment.keyring_group == "guardian-acs-key"
    assert deployment.bundle.banned_model_digests == {DIGEST}


def test_serve_refuses_a_policy_file_with_model_arguments(tmp_path, monkeypatch, capsys):
    code, deployment = _serve(
        tmp_path, monkeypatch, "--policy", str(_policy(tmp_path)), "--banned-model", DIGEST
    )
    assert code == 2 and deployment is None
    assert "can't be combined" in capsys.readouterr().err


def test_the_guardian_opens_its_keyring_with_the_shared_group(tmp_path, monkeypatch):
    seen = {}

    def keyring_of(path, **kwargs):
        seen.update(kwargs)
        raise KeyringError("captured")

    monkeypatch.setattr(assembly, "Keyring", keyring_of)
    deployment = assembly.DeploymentConfig(
        store_dir=tmp_path,
        keyring_path=tmp_path / "k",
        trace_path=None,
        timeout_default_ms=2000,
        keyring_group="guardian-acs-key",
    )
    with pytest.raises(KeyringError):
        assembly.build_guardian(deployment)
    assert seen == {"shared_group": "guardian-acs-key", "forbidden_dirs": FORBIDDEN_DIRS}


ABSOLUTE = Path(__file__).resolve().anchor  # "/" on POSIX, "C:\\" on Windows
BASE_ENV = {
    "GUARDIAN_ACS_GUARDIAN_URL": "http://127.0.0.1:8095/acs/v0.1",
    "GUARDIAN_ACS_KEYRING": str(Path(ABSOLUTE, "var", "lib", "guardian-acs", "keyring.json")),
    "GUARDIAN_ACS_AUDIT_DIR": str(Path(ABSOLUTE, "home", "op", "audit")),
}


@pytest.mark.parametrize(
    "extra, reason",
    [
        ({"GUARDIAN_ACS_KEYRING_GROUP": "guardian-acs-key"}, "keyring_sharing_incomplete"),
        ({"GUARDIAN_ACS_KEYRING_OWNER": "guardian-acs"}, "keyring_sharing_incomplete"),
        (
            {"GUARDIAN_ACS_KEYRING_GROUP": "Hera", "GUARDIAN_ACS_KEYRING_OWNER": "guardian-acs"},
            "keyring_sharing_invalid",
        ),
        (
            {"GUARDIAN_ACS_KEYRING_GROUP": "guardian-acs-key", "GUARDIAN_ACS_KEYRING_OWNER": "a b"},
            "keyring_sharing_invalid",
        ),
    ],
)
def test_the_client_needs_both_sharing_names_or_neither(extra, reason):
    with pytest.raises(GuardConfigError, match=reason):
        load_client_config({**BASE_ENV, **extra})
