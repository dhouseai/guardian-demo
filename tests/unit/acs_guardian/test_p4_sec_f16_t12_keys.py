# component: p4_security_test_suite
# role: acs_f16_t12_key_lifecycle_tests
# consumes: guardian/shared/acs (keyring, keygen), guardian/acs_guardian (binding),
#           guardian/shared/acs_client
# produces: pytest_results
# db_role: none

"""F16-T12 (AD-3; the brief's key lifecycle): the pre-shared keyring file,
its provisioning, rotation, revocation and generation pinning, and the
session-to-key binding on both sides. Synthetic keys in tmp directories."""

import base64
import json
import os

import pytest

from guardian.shared.acs.keygen import init_keyring, key_status, main, revoke_key, rotate_keyring
from guardian.shared.acs.keyring import REPO_ROOT, Keyring, KeyringError, parse_keyring
from guardian.shared.acs_client.errors import GuardUnavailable
from tests.unit.acs_client.acs_support import make_guardian, session


def _document(**overrides):
    key = {"key_id": "hk-0123456789abcdef", "status": "active",
           "ikm": base64.b64encode(bytes(range(32))).decode()}
    document = {"format": "guardian-keyring-v1", "active_key_id": key["key_id"], "keys": [key]}
    document.update(overrides)
    return document


def _bytes(document):
    return json.dumps(document).encode()


def test_a_valid_keyring_parses_and_exposes_no_key_material_in_repr():
    snapshot = parse_keyring(_bytes(_document()))
    entry = snapshot.entries["hk-0123456789abcdef"]
    assert snapshot.active_key_id == "hk-0123456789abcdef" and len(entry.ikm) == 32
    assert "ikm" not in repr(entry) and base64.b64encode(entry.ikm).decode() not in repr(entry)


@pytest.mark.parametrize("change, rule", [
    ({"format": "other"}, "format"),
    ({"keys": []}, "no keys"),
    ({"active_key_id": "hk-ffffffffffffffff"}, "exactly one key"),
    ({"keys": [{"key_id": "k1", "status": "active", "ikm": "AA=="}]}, "key_id"),
    ({"keys": [{"key_id": "hk-0123456789abcdef", "status": "active",
                "ikm": base64.b64encode(bytes(31)).decode()}]}, "shorter than 32"),
    ({"keys": [{"key_id": "hk-0123456789abcdef", "status": "active", "ikm": "not base64!"}]},
     "Base64"),
    ({"keys": [{"key_id": "hk-0123456789abcdef", "status": "paused",
                "ikm": base64.b64encode(bytes(32)).decode()}]}, "status"),
])
def test_invalid_keyrings_are_refused_with_a_rule_never_a_key(change, rule):
    with pytest.raises(KeyringError) as caught:
        parse_keyring(_bytes(_document(**change)))
    assert rule in str(caught.value)


def test_two_actives_or_a_duplicate_id_are_refused():
    key = _document()["keys"][0]
    with pytest.raises(KeyringError):
        parse_keyring(_bytes(_document(keys=[key, dict(key)])))
    second = {**key, "key_id": "hk-1111111111111111"}
    with pytest.raises(KeyringError):
        parse_keyring(_bytes(_document(keys=[key, second])))


def test_the_keyring_must_be_absolute_and_outside_the_repository(tmp_path):
    with pytest.raises(KeyringError, match="absolute"):
        Keyring("relative/keyring.json")
    with pytest.raises(KeyringError, match="outside the repository"):
        Keyring(REPO_ROOT / "secrets" / "keyring.json")


def test_keygen_writes_csprng_keys_and_no_default_exists(tmp_path):
    path = tmp_path / "keyring.json"
    with pytest.raises(KeyringError):
        Keyring(path).active()  # nothing works before init
    key_id = init_keyring(path)
    keyring = Keyring(path)
    assert keyring.active_key_id() == key_id and len(keyring.active()[1]) == 32
    other = tmp_path / "other.json"
    init_keyring(other)
    assert Keyring(other).active()[1] != keyring.active()[1]
    with pytest.raises(KeyringError, match="already exists"):
        init_keyring(path)
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_rotation_keeps_old_sessions_verifiable_and_new_ones_on_the_new_key(tmp_path):
    path = tmp_path / "keyring.json"
    first = init_keyring(path)
    keyring = Keyring(path)
    old_ikm = keyring.resolve(first)
    second = rotate_keyring(path)
    assert keyring.active_key_id() == second  # re-read without a restart
    assert keyring.resolve(first) == old_ikm  # retired: still resolves (pinned sessions)
    assert dict(key_status(path)) == {first: "retired", second: "active"}


def test_revocation_resolves_nothing_and_the_active_key_cant_be_revoked(tmp_path):
    path = tmp_path / "keyring.json"
    first = init_keyring(path)
    with pytest.raises(KeyringError, match="rotate first"):
        revoke_key(path, first)
    rotate_keyring(path)
    revoke_key(path, first)
    with pytest.raises(KeyError):
        Keyring(path).resolve(first)


def test_a_re_keyed_id_is_refused_for_good(tmp_path):
    path = tmp_path / "keyring.json"
    key_id = init_keyring(path)
    keyring = Keyring(path)
    keyring.resolve(key_id)
    document = json.loads(path.read_text())
    document["keys"][0]["ikm"] = base64.b64encode(bytes(range(1, 33))).decode()
    path.write_text(json.dumps(document))
    with pytest.raises(KeyError):
        keyring.resolve(key_id)
    with pytest.raises(KeyringError):
        keyring.active()


def test_a_broken_file_is_an_error_not_the_last_good_keyring(tmp_path):
    path = tmp_path / "keyring.json"
    init_keyring(path)
    keyring = Keyring(path)
    keyring.active()
    path.write_text("{ not json")
    with pytest.raises(KeyringError):
        keyring.active()
    with pytest.raises(KeyringError):
        keyring.resolve("hk-0123456789abcdef")


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_a_group_or_world_accessible_keyring_is_refused(tmp_path):
    path = tmp_path / "keyring.json"
    init_keyring(path)
    os.chmod(path, 0o640)
    with pytest.raises(KeyringError, match="group or others"):
        Keyring(path).active()


def test_keygen_cli_prints_ids_and_statuses_never_material(tmp_path, capsys):
    path = tmp_path / "keyring.json"
    assert main(["init", str(path)]) == 0
    assert main(["rotate", str(path)]) == 0
    assert main(["status", str(path)]) == 0
    out = capsys.readouterr().out
    ikms = [key["ikm"] for key in json.loads(path.read_text())["keys"]]
    assert "retired" in out and "active" in out and not any(ikm in out for ikm in ikms)
    assert main(["revoke", str(path), "hk-0000000000000000"]) == 1


def test_a_session_is_pinned_and_new_sessions_use_the_active_key(tmp_path):
    guardian = make_guardian(tmp_path)
    channel = session(guardian)
    channel.handshake()
    pinned = guardian.binding.pinned(channel.session_id)
    assert pinned == channel.key_id == guardian.keyring.active_key_id()
    rotate_keyring(guardian.keyring_path)
    assert guardian.binding(channel.session_id) == pinned  # the old session keeps its key
    fresh = session(guardian)
    assert fresh.key_id != pinned  # a new client session takes the new active key
    fresh.handshake()


def test_a_client_holding_a_retired_key_cant_start_a_session(tmp_path):
    guardian = make_guardian(tmp_path)
    stale = session(guardian)  # pinned to the key that is active now
    rotate_keyring(guardian.keyring_path)
    with pytest.raises(GuardUnavailable, match="guardian_error_-32004"):
        stale.handshake()


def test_revocation_ends_the_sessions_using_the_key(tmp_path):
    from guardian.shared.acs_client.classes import classify
    from guardian.shared.acs_client.payloads import turn_start
    guardian = make_guardian(tmp_path)
    channel = session(guardian)
    channel.handshake()
    rotate_keyring(guardian.keyring_path)
    revoke_key(guardian.keyring_path, channel.key_id)
    with pytest.raises(GuardUnavailable, match="guardian_error_-32004"):
        channel.step(classify("turn.start"), turn_start("t-1"), turn_id="t-1")
