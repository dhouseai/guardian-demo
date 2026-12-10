# component: acs_guardian_test_suite
# role: acs_d1b_settings_tests
# consumes: guardian/acs_guardian (store, engine, assembly, __main__)
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only)

"""D-1b: the tenant id form as a setting (b.4), with the fixed tenant id
check no pattern can widen, and the forbidden directories (b.5), which add
to the repository and never replace it."""

import re

import pytest

from guardian.acs_guardian import __main__ as guardian_main
from guardian.acs_guardian.assembly import DeploymentConfig, build_guardian
from guardian.acs_guardian.policy_file import PolicyFileError, load_policy_file
from guardian.acs_guardian.store import (
    TENANT_ID,
    ChainStore,
    StoreError,
    safe_tenant_id,
    tenant_file_name,
)
from guardian.shared.acs import keygen
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.keygen import init_keyring
from guardian.shared.acs.keyring import (
    FORBIDDEN_DIRS,
    REPO_ROOT,
    Keyring,
    KeyringError,
    inside_forbidden,
)

ANYTHING = re.compile(r".*", re.DOTALL)
ESCAPES = ["../x", "..", "a/b", "a\\b", "C:x", "a\x00b", "a\nb", "a\x7fb", "x" * 65, ""]


# ------------------------------------------------------- b.4 the tenant id form
def test_the_default_form_is_heras():
    store_pattern = ChainStore.__init__.__kwdefaults__["tenant_id_pattern"]
    assert store_pattern is TENANT_ID
    assert DeploymentConfig.__dataclass_fields__["tenant_id_pattern"].default is TENANT_ID


@pytest.mark.parametrize("tenant", ESCAPES)
def test_a_permissive_pattern_still_cant_name_an_unsafe_file(tmp_path, tenant):
    store = ChainStore(tmp_path / "s", tenant_id_pattern=ANYTHING)
    assert ANYTHING.fullmatch(tenant) and not safe_tenant_id(tenant)
    assert not store.accepts_tenant(tenant)
    with pytest.raises(StoreError, match="invalid tenant id"):
        store.open_session(tenant, "s-1", "hk-0000000000000000", "2026-10-31T00:00:00Z")


def test_a_permissive_pattern_keeps_every_file_in_the_store(tmp_path):
    root = tmp_path / "s"
    store = ChainStore(root, tenant_id_pattern=ANYTHING)
    assert not ChainStore(tmp_path / "d").accepts_tenant("acme.eu")  # HERA's form has no dot
    store.open_session("acme.eu", "s-1", "hk-0000000000000000", "2026-10-31T00:00:00Z")
    assert store.session("acme.eu", "s-1")["status"] == "open"
    store.close()
    outside = [path for path in tmp_path.rglob("*") if path.is_file() and root not in path.parents]
    assert [path.relative_to(tmp_path).as_posix() for path in outside] == ["d/store-layout"]
    assert (root / tenant_file_name("acme.eu")).is_file()


def test_the_pattern_must_be_a_compiled_str_pattern(tmp_path):
    for pattern in ("[a-z]+", re.compile(rb"[a-z]+")):
        with pytest.raises(StoreError, match="compiled str pattern"):
            ChainStore(tmp_path / "s", tenant_id_pattern=pattern)


def _guardian(tmp_path, pattern):
    keyring = tmp_path / "keyring.json"
    init_keyring(keyring)
    return build_guardian(DeploymentConfig(
        store_dir=tmp_path / "store", keyring_path=keyring, trace_path=None,
        timeout_default_ms=2000, tenant_id_pattern=pattern), keyring=Keyring(keyring))


def test_the_engine_checks_with_the_stores_pattern(tmp_path):
    guardian = _guardian(tmp_path, re.compile(r"[a-z.]{1,64}", re.ASCII))
    guardian.engine.prepare({"tenant_id": "acme.eu"}, "s-1")
    for tenant in ("tenant-f16", "../acme", None):  # the first is HERA's form, not this one
        with pytest.raises(AcsError, match="session.tenant_required"):
            guardian.engine.prepare({"tenant_id": tenant}, "s-2")
    guardian.store.close()


def test_serve_takes_a_tenant_id_pattern(tmp_path, monkeypatch, capsys):
    seen = {}

    def capture(deployment):
        seen["deployment"] = deployment
        raise ValueError("captured")
    monkeypatch.setattr(guardian_main, "build_guardian", capture)
    base = ["serve", "--store", str(tmp_path / "s"), "--keyring", str(tmp_path / "k"),
            "--trace", str(tmp_path / "t")]
    assert guardian_main.main(base) == 2
    assert seen["deployment"].tenant_id_pattern is TENANT_ID
    assert guardian_main.main([*base, "--tenant-id-pattern", "[a-z.]{1,64}"]) == 2
    assert seen["deployment"].tenant_id_pattern.pattern == "[a-z.]{1,64}"
    assert seen["deployment"].tenant_id_pattern.flags & re.ASCII
    with pytest.raises(SystemExit) as exited:
        guardian_main.main([*base, "--tenant-id-pattern", "("])
    assert exited.value.code == 2 and "not a regular expression" in capsys.readouterr().err


def test_agbom_and_verify_chain_take_the_pattern_too(tmp_path, capsys):
    store = ChainStore(tmp_path / "s", tenant_id_pattern=ANYTHING)  # D-3c: they read only,
    store.open_session("acme.eu", "s-0", "hk-0000000000000000", "2026-11-04T00:00:00Z")
    store.close()  # so the store and the tenant's file must exist first
    common = ["--store", str(tmp_path / "s"), "--tenant", "acme.eu", "--session", "s-1"]
    for command in ("agbom", "verify-chain"):
        assert guardian_main.main([command, *common]) == 2  # HERA's form refuses the dot
        assert "invalid tenant id" in capsys.readouterr().err
    assert guardian_main.main(["agbom", *common, "--tenant-id-pattern", "[a-z.]+"]) == 1
    assert "no AgBOM" in capsys.readouterr().out


# ---------------------------------------------- D-1d review: R-17 and R-18
def test_tenants_that_differ_only_in_case_never_share_a_chain(tmp_path):
    """R-17: on NTFS, APFS and /mnt/c, `tenant-Acme` and `tenant-acme` would be one file."""
    root = tmp_path / "s"
    store = ChainStore(root)
    store.open_session("Acme", "s-1", "hk-0000000000000000", "2026-11-04T00:00:00Z")
    assert store.session("acme", "s-1") is None
    store.open_session("acme", "s-2", "hk-0000000000000000", "2026-11-04T00:00:00Z")
    assert store.session("Acme", "s-2") is None and store.session("Acme", "s-1") is not None
    store.close()
    names = sorted(path.name for path in root.glob("*.sqlite3"))
    assert names == sorted([tenant_file_name("Acme"), tenant_file_name("acme")])
    assert tenant_file_name("Acme") == "tenant-41636d65.sqlite3"


@pytest.mark.parametrize("tenant, safe", [("é" * 32, True), ("é" * 33, False),
                                          ("\ud800", False)])
def test_the_fixed_check_counts_utf8_bytes(tenant, safe):
    """64 bytes at most, so a hex file name stays under 150 characters."""
    assert safe_tenant_id(tenant) is safe
    assert len(tenant_file_name("x" * 64)) == 143


def test_startup_names_a_store_file_it_cant_accept(tmp_path):
    """R-18: refuse to start, naming the file, rather than leave its sessions open."""
    store = ChainStore(tmp_path / "store", tenant_id_pattern=ANYTHING)
    store.open_session("acme.eu", "s-1", "hk-0000000000000000", "2026-11-04T00:00:00Z")
    store.close()
    with pytest.raises(StoreError, match=re.escape(tenant_file_name("acme.eu"))):
        _guardian(tmp_path, TENANT_ID)  # HERA's default form has no dot
    (tmp_path / "store" / tenant_file_name("acme.eu")).unlink()
    (tmp_path / "store" / "tenant-acme.sqlite3").write_bytes(b"")  # the old, unencoded name
    with pytest.raises(StoreError, match="not a store file name: tenant-acme.sqlite3"):
        ChainStore(tmp_path / "store").terminate_open_sessions("2026-11-04T00:00:00Z")


def test_startup_ends_every_tenants_open_sessions(tmp_path):
    store = ChainStore(tmp_path / "store")
    for tenant in ("Acme", "acme"):
        store.open_session(tenant, "s-1", "hk-0000000000000000", "2026-11-04T00:00:00Z")
    store.close()
    guardian = _guardian(tmp_path, TENANT_ID)
    assert guardian.terminated_at_start == 2
    assert guardian.store.session("Acme", "s-1")["status"] == "terminated_restart"
    guardian.store.close()


# ------------------------------------------------- b.5 the forbidden directories
def test_the_setting_adds_directories_and_never_drops_the_repository(tmp_path):
    extra = tmp_path / "private"
    assert FORBIDDEN_DIRS == (REPO_ROOT,)
    assert inside_forbidden(REPO_ROOT / "x", ()) and inside_forbidden(REPO_ROOT / "x", (extra,))
    assert inside_forbidden((extra / "k.json").resolve(), (extra,))
    assert not inside_forbidden((tmp_path / "k.json").resolve(), (extra,))
    with pytest.raises(TypeError, match="tuple of paths"):
        inside_forbidden(tmp_path, [extra])


def test_each_loader_refuses_a_forbidden_directory_with_the_same_message(tmp_path):
    extra = tmp_path / "private"
    extra.mkdir()
    ring = extra / "keyring.json"
    init_keyring(ring)
    (extra / "policy.json").write_text("{}", encoding="utf-8")
    with pytest.raises(KeyringError, match="must live outside the repository"):
        Keyring(ring, forbidden_dirs=(extra,))
    with pytest.raises(StoreError, match="must live outside the repository"):
        ChainStore(extra / "store", forbidden_dirs=(extra,))
    with pytest.raises(PolicyFileError, match="must live outside the repository"):
        load_policy_file(extra / "policy.json", forbidden_dirs=(extra,), check_permissions=False)
    with pytest.raises(StoreError, match="must live outside the repository"):
        ChainStore(REPO_ROOT / "memory" / "acs", forbidden_dirs=())  # () keeps the repository
    assert Keyring(ring, forbidden_dirs=(tmp_path / "other",)).active()[0].startswith("hk-")


@pytest.mark.parametrize("inside", ["repository", "extra"])
def test_a_trace_file_in_a_forbidden_directory_is_refused(tmp_path, capsys, inside):
    """R-20: the trace is refused where the keyring, store and policy file are."""
    extra = tmp_path / "private"
    trace = REPO_ROOT / "trace.jsonl" if inside == "repository" else extra / "trace.jsonl"
    with pytest.raises(ValueError, match="trace file must live outside the repository"):
        DeploymentConfig(store_dir=tmp_path / "s", keyring_path=tmp_path / "k",
                         trace_path=trace, timeout_default_ms=2000,
                         forbidden_dirs=(REPO_ROOT, extra))
    args = ["serve", "--store", str(tmp_path / "s"), "--keyring", str(tmp_path / "k"),
            "--trace", str(trace), "--forbidden-dir", str(extra)]
    assert guardian_main.main(args) == 2
    assert "trace file must live outside the repository" in capsys.readouterr().err
    assert not trace.exists()


def test_serve_adds_its_forbidden_dirs_to_the_repository(tmp_path, monkeypatch, capsys):
    seen = {}

    def capture(deployment):
        seen["deployment"] = deployment
        raise ValueError("captured")
    monkeypatch.setattr(guardian_main, "build_guardian", capture)
    extra = tmp_path / "private"
    base = ["serve", "--store", str(tmp_path / "s"), "--keyring", str(tmp_path / "k"),
            "--trace", str(tmp_path / "t"), "--forbidden-dir", str(extra)]
    assert guardian_main.main(base) == 2
    assert seen["deployment"].forbidden_dirs == (REPO_ROOT, extra.resolve())
    extra.mkdir()
    policy = extra / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    seen.clear()
    assert guardian_main.main([*base, "--policy", str(policy)]) == 2 and not seen
    assert "must live outside the repository" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--banned-model", "--allowed-model"])
@pytest.mark.parametrize("digest", ["A" * 64, " " + "a" * 64, "a" * 63])
def test_serve_refuses_a_model_digest_the_policy_file_would_refuse(
    tmp_path, monkeypatch, capsys, option, digest
):
    """A digest that can never match a model (the AgBOM's are lowercase hex)
    would ban nothing; serve refuses it, as the policy file does."""
    monkeypatch.setattr(guardian_main, "build_guardian", pytest.fail)
    base = ["serve", "--store", str(tmp_path / "s"), "--keyring", str(tmp_path / "k"),
            "--trace", str(tmp_path / "t")]
    assert guardian_main.main([*base, option, digest]) == 2
    assert f"{option} must be a list of 64-digit lowercase hex digests" in capsys.readouterr().err


def test_keygen_refuses_a_keyring_in_a_forbidden_directory(tmp_path, capsys):
    extra = tmp_path / "private"
    extra.mkdir()
    assert keygen.main(["init", str(extra / "k.json"), "--forbidden-dir", str(extra)]) == 1
    assert not (extra / "k.json").exists()
    assert "must live outside the repository" in capsys.readouterr().err
    # the repository is always forbidden; the missing folder means nothing is written either way
    assert keygen.main(["init", str(REPO_ROOT / "d1b-missing" / "k.json")]) == 1
    assert "must live outside the repository" in capsys.readouterr().err
    assert keygen.main(["init", str(tmp_path / "k.json"), "--forbidden-dir", str(extra)]) == 0
