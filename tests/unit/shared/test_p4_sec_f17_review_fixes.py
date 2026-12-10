# component: shared_mimo_hub
# role: test_p4_sec_f17_review_fixes
# consumes: guardian/shared/jwt_key_config.py, guardian/shared/auth_manager.py
# produces: test_results
# db_role: none
"""P4-SEC F17 code-review fixes (2026-10-21), on synthetic inputs: a
configured JWT key fails closed (finding 1). The compose-file findings (5 to
9) went with the compose files (D-0)."""

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from guardian.shared.auth_manager import AuthManager, KeyConfigError

# ---------------------------------------------------------------- finding 1
ENV = (
    "GUARDIAN_JWT_PRIVATE_KEY_PEM",
    "GUARDIAN_JWT_PUBLIC_KEY_PEM",
    "GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE",
    "GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE",
    "GUARDIAN_JWT_KEY_ROLE",
)


@pytest.fixture
def keys(monkeypatch, tmp_path):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)

    def write(name, data):
        path = tmp_path / name
        path.write_bytes(data)
        return str(path)

    return write


def _rsa():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _private_pem(key):
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def _public_pem(key):
    return key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )


@pytest.mark.parametrize("kind", ["PRIVATE", "PUBLIC"])
@pytest.mark.parametrize("data", [b"", b"  \r\n"])
def test_an_empty_key_file_fails_closed(monkeypatch, keys, kind, data):
    monkeypatch.setenv(f"GUARDIAN_JWT_{kind}_KEY_PEM_FILE", keys("key.pem", data))
    with pytest.raises(KeyConfigError, match="is empty"):
        AuthManager()


@pytest.mark.parametrize("kind", ["PRIVATE", "PUBLIC"])
def test_a_malformed_key_file_fails_at_construction(monkeypatch, keys, kind):
    monkeypatch.setenv(f"GUARDIAN_JWT_{kind}_KEY_PEM_FILE", keys("key.pem", b"not a pem"))
    with pytest.raises(KeyConfigError, match="not a readable PEM key"):
        AuthManager()


def test_a_private_key_given_as_the_public_key_fails(monkeypatch, keys):
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", keys("pub.pem", _private_pem(_rsa())))
    with pytest.raises(KeyConfigError):
        AuthManager()


@pytest.mark.parametrize("kind", ["PRIVATE", "PUBLIC"])
def test_a_non_rsa_key_fails(monkeypatch, keys, kind):
    key = ec.generate_private_key(ec.SECP256R1())
    pem = _private_pem(key) if kind == "PRIVATE" else _public_pem(key)
    monkeypatch.setenv(f"GUARDIAN_JWT_{kind}_KEY_PEM_FILE", keys("key.pem", pem))
    with pytest.raises(KeyConfigError, match="not an RSA key"):
        AuthManager()


def test_a_mismatched_key_pair_fails(monkeypatch, keys):
    monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE", keys("priv.pem", _private_pem(_rsa())))
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", keys("pub.pem", _public_pem(_rsa())))
    with pytest.raises(KeyConfigError, match="doesn't match"):
        AuthManager()


def test_a_matching_key_pair_issues_and_verifies(monkeypatch, keys):
    key = _rsa()
    monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE", keys("priv.pem", _private_pem(key)))
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", keys("pub.pem", _public_pem(key)))
    manager = AuthManager()
    token = manager.create_access_token(user_id="u1", tenant_id="t1", role="consumer")
    assert manager.verify_access_token(token)["sub"] == "u1"


def test_a_bad_inline_key_fails_too(monkeypatch, keys):
    monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM", "-----BEGIN PRIVATE KEY-----\nx\n")
    with pytest.raises(KeyConfigError, match="GUARDIAN_JWT_PRIVATE_KEY: not a readable PEM key"):
        AuthManager()


# ------------------------------------------- F17 finalisation: the fallback boundary
def test_without_a_role_and_keys_each_instance_gets_its_own_dev_key(keys):
    # The permitted context: tests and standalone runs construct AuthManager()
    # with nothing configured and no GUARDIAN_JWT_KEY_ROLE.
    first, second = AuthManager(), AuthManager()
    token = first.create_access_token(user_id="u1", tenant_id="t1", role="consumer")
    assert first.verify_access_token(token)["sub"] == "u1"
    assert first._public_key_pem != second._public_key_pem


@pytest.mark.parametrize("role", ["issuer", "verifier"])
@pytest.mark.parametrize("value", [None, ""])
def test_a_deployed_service_without_its_key_never_gets_a_generated_one(
    monkeypatch, keys, role, value
):
    # Compose substitutes "" for a variable missing from .env.
    monkeypatch.setenv("GUARDIAN_JWT_KEY_ROLE", role)
    if value is not None:
        monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE", value)
        monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", value)
    with pytest.raises(
        KeyConfigError, match=f"GUARDIAN_JWT_KEY_ROLE={role} needs .*no key is generated"
    ):
        AuthManager()


def test_an_issuer_given_only_the_public_key_fails(monkeypatch, keys):
    monkeypatch.setenv("GUARDIAN_JWT_KEY_ROLE", "issuer")
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", keys("pub.pem", _public_pem(_rsa())))
    with pytest.raises(KeyConfigError, match="issuer needs GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE"):
        AuthManager()


def test_a_verifier_given_the_private_key_fails(monkeypatch, keys):
    key = _rsa()
    monkeypatch.setenv("GUARDIAN_JWT_KEY_ROLE", "verifier")
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", keys("pub.pem", _public_pem(key)))
    monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE", keys("priv.pem", _private_pem(key)))
    with pytest.raises(KeyConfigError, match="verifier needs .* and no private key"):
        AuthManager()


@pytest.mark.parametrize("role", ["", "Issuer", "signer"])
def test_an_unknown_role_fails(monkeypatch, keys, role):
    monkeypatch.setenv("GUARDIAN_JWT_KEY_ROLE", role)
    with pytest.raises(KeyConfigError, match="GUARDIAN_JWT_KEY_ROLE must be one of"):
        AuthManager()


def test_both_an_inline_key_and_a_file_for_one_key_fail(monkeypatch, keys):
    key = _rsa()
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM", _public_pem(key).decode())
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", keys("pub.pem", _public_pem(key)))
    with pytest.raises(KeyConfigError, match="not both"):
        AuthManager()


@pytest.mark.parametrize("role", [None, "verifier"])
def test_a_missing_configured_file_names_the_variable_and_path(monkeypatch, keys, tmp_path, role):
    if role:
        monkeypatch.setenv("GUARDIAN_JWT_KEY_ROLE", role)
    missing = str(tmp_path / "jwt_public.pem")
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", missing)
    with pytest.raises(
        FileNotFoundError, match="GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE names a missing file"
    ) as error:
        AuthManager()
    assert error.value.filename == missing


@pytest.mark.parametrize("role", ["issuer", "verifier"])
def test_a_deployed_service_with_its_valid_key_loads_it(monkeypatch, keys, role):
    key = _rsa()
    if role == "issuer":
        monkeypatch.setenv("GUARDIAN_JWT_PRIVATE_KEY_PEM_FILE", keys("priv.pem", _private_pem(key)))
    monkeypatch.setenv("GUARDIAN_JWT_PUBLIC_KEY_PEM_FILE", keys("pub.pem", _public_pem(key)))
    monkeypatch.setenv("GUARDIAN_JWT_KEY_ROLE", role)
    manager = AuthManager()
    assert manager._public_key_pem == _public_pem(key)
    assert (manager._private_key_pem is None) == (role == "verifier")
