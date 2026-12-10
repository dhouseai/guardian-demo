# component: p4_security_test_suite
# role: acs_f16_t04_t16_chain_and_audit_tests
# consumes: guardian/acs_guardian (store, engine, entries, chain_verify), guardian/shared/acs_client
# produces: pytest_results
# db_role: sqlite_wal_append_only (tmp stores only)

"""F16-T04 and T16: the SessionContext chain (C-31 to C-33, §8.2, §8.6),
tenant-partitioned SQLite WAL persistence synced per round trip (AD-4), the
restart rule, sealing, CHAIN_MISMATCH, published-head validation, and
ACS-Audit's request_hash, timestamp and provenance_summary on every entry."""

import hashlib
import json
import sqlite3

import pytest

from guardian.acs_guardian.chain_verify import check_published_heads, verify_session_chain
from guardian.acs_guardian.entries import request_hash
from guardian.acs_guardian.store import ChainStore, StoreError, tenant_file_name
from guardian.shared.acs.canonical import canonicalize
from guardian.shared.acs.chain import verify_chain
from guardian.shared.acs.keyring import REPO_ROOT
from guardian.shared.acs.schemas import validator
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.classes import classify
from guardian.shared.acs_client.errors import GuardUnavailable
from tests.unit.acs_client.acs_support import TENANT, make_guardian, opened


def _entries(guardian, channel):
    return guardian.store.entries(TENANT, channel.session_id)


def test_every_content_bearing_step_is_chained_and_its_head_published(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    entries = _entries(guardian, channel)
    assert [e["step_type"] for e in entries] == [
        "steps/sessionStart", "agbom/snapshot", "steps/turnStart"]
    assert entries[0].get("previous_hash") is None
    assert verify_chain(entries) == channel.head == entries[-1]["entry_hash"]
    for entry in entries:
        assert validator("context-entry.json").is_valid(entry)
        assert entry["step_id"] == entry["step_id"].lower() and entry["entry_id"]


def test_the_published_head_is_inside_the_signed_response(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    sent = []
    original = channel._transport.exchange

    def capture(body, **kwargs):
        reply = original(body, **kwargs)
        sent.append(json.loads(reply))
        return reply
    channel._transport.exchange = capture
    channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1), turn_id=turn)
    result = sent[-1]["result"]
    assert result["chain_hash"] == channel.head and "signature" in result
    tampered = json.loads(json.dumps(sent[-1]))
    tampered["result"]["chain_hash"] = "0" * 64
    from guardian.shared.acs.signing import verify_response
    assert not verify_response(tampered, session_id=channel.session_id,
                               resolver=guardian.keyring.resolve).verified


def test_audit_profile_fields_are_on_every_entry(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    query = factory.new("user_input", "hera:query")
    channel.step(classify("user.message"), payloads.user_message("synthetic question", query),
                 turn_id=turn)
    entry = _entries(guardian, channel)[-1]
    assert set(entry) >= {"request_hash", "timestamp", "provenance_summary", "previous_hash"}
    assert entry["provenance_summary"]["origins_seen"] == ["user_input"]
    assert entry["provenance_summary"]["entry_count"] == 1
    store_bytes = (tmp_path / "store" / tenant_file_name(TENANT)).read_bytes()
    assert b"synthetic question" not in store_bytes  # the hash commits; content isn't stored


def test_request_hash_is_jcs_of_params_without_the_signature():
    params = {"acs_version": "0.1.0", "request_id": "x", "payload": {"b": 1, "a": "é"},
              "signature": {"algorithm": "HMAC-SHA256", "value": "v", "key_id": "k"}}
    expected = hashlib.sha256(canonicalize({k: v for k, v in params.items()
                                            if k != "signature"})).hexdigest()
    assert request_hash(params) == expected
    assert request_hash({**params, "signature": {"other": 1}}) == expected
    assert request_hash({**params, "payload": {"b": 2, "a": "é"}}) != expected


def test_the_store_is_append_only_and_tenant_partitioned(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, _, _ = opened(guardian)
    other, _, _ = opened(guardian, tenant="tenant-other", user="user-other",
                         hera_session="s-other")
    files = sorted(p.name for p in (tmp_path / "store").glob("*.sqlite3"))
    assert files == sorted(tenant_file_name(t) for t in (TENANT, "tenant-other"))
    assert guardian.store.session("tenant-other", channel.session_id) is None
    assert guardian.store.session(TENANT, other.session_id) is None
    connection = sqlite3.connect(tmp_path / "store" / tenant_file_name(TENANT))
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        connection.execute("UPDATE entries SET decision = 'allow'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        connection.execute("DELETE FROM entries")
    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    connection.close()


def test_the_store_runs_wal_with_full_sync(tmp_path):
    store = ChainStore(tmp_path / "s")
    store.open_session("t", "11111111-2222-4333-8444-555555555555", "hk-0", "2026-10-20T00:00:00Z")
    connection, _ = store._tenant("t")
    assert connection.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
    with pytest.raises(StoreError):
        ChainStore(REPO_ROOT / "memory" / "acs")


def test_a_failed_chain_write_is_an_error_never_an_unchained_allow(tmp_path, monkeypatch):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)

    def broken(*args, **kwargs):
        raise StoreError("disk full (synthetic)")
    monkeypatch.setattr(guardian.store, "append", broken)
    with pytest.raises(GuardUnavailable, match="guardian_error_-32603"):
        channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1), turn_id=turn)


def test_a_wrong_client_head_is_chain_mismatch(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    channel.head = "f" * 64
    with pytest.raises(GuardUnavailable, match="guardian_error_-32007"):
        channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1), turn_id=turn)


def test_a_request_for_another_tenant_in_the_session_is_refused(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    channel.tenant_id = "tenant-victim"
    with pytest.raises(GuardUnavailable, match="guardian_error_-32000"):
        channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1), turn_id=turn)
    assert guardian.store.session("tenant-victim", channel.session_id) is None


def test_an_answer_that_publishes_no_new_head_is_refused(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)

    class SameHead:
        def __init__(self, inner, head):
            self.inner, self.head = inner, head

        def exchange(self, body, **kwargs):
            reply = json.loads(self.inner.exchange(body, **kwargs))
            from guardian.shared.acs.signing import sign_response
            params = json.loads(body)["params"]
            result = {k: v for k, v in reply["result"].items() if k != "signature"}
            result["chain_hash"] = self.head  # a Guardian that didn't chain the step
            return json.dumps(sign_response({**reply, "result": result},
                                            session_id=params["metadata"]["session_id"],
                                            key_id=params["signature"]["key_id"],
                                            ikm=guardian.keyring.resolve(
                                                params["signature"]["key_id"]))).encode()
    channel._transport = SameHead(channel._transport, channel.head)
    with pytest.raises(GuardUnavailable, match="chain_not_published"):
        channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1), turn_id=turn)


def test_session_end_seals_the_chain_and_the_session(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1), turn_id=turn)
    end = channel.step(classify("session.end"), payloads.session_end("completed", channel.head, 4))
    assert end.decision == "allow"
    assert guardian.store.session(TENANT, channel.session_id)["status"] == "sealed"
    with pytest.raises(GuardUnavailable, match="guardian_error_-32003"):
        channel.step(classify("turn.start"), payloads.turn_start("t2"), turn_id="t2")
    result = verify_session_chain(guardian.store, TENANT, channel.session_id)
    assert result["ok"] and result["status"] == "sealed" and result["entries"] == 5


def test_a_wrong_final_chain_hash_is_denied_and_recorded(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, _, _ = opened(guardian)
    decision = channel.step(classify("session.end"),
                            payloads.session_end("error", "e" * 64, 3))
    assert decision.decision == "deny" and "chain_mismatch" in decision.reason_codes
    assert guardian.store.session(TENANT, channel.session_id)["status"] == "sealed_mismatch"


def test_a_restart_terminates_live_sessions(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    guardian.store.close()
    restarted = make_guardian(tmp_path, keyring_path=guardian.keyring_path)
    assert restarted.terminated_at_start == 1
    assert restarted.store.session(TENANT, channel.session_id)["status"] == "terminated_restart"
    channel._transport.core = restarted.core
    with pytest.raises(GuardUnavailable, match="guardian_error_-32003"):
        channel.step(classify("turn.end"), payloads.turn_end(turn, "completed", 1), turn_id=turn)


def test_an_ended_session_cant_be_reopened(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, _, _ = opened(guardian)
    channel.step(classify("session.end"), payloads.session_end("completed", channel.head, 3))
    channel.hello, channel.head = None, None
    with pytest.raises(GuardUnavailable, match="startup_refused"):
        channel.handshake()


def test_verify_chain_detects_a_rewritten_store(tmp_path):
    guardian = make_guardian(tmp_path)
    channel, factory, turn = opened(guardian)
    published = [e["entry_hash"] for e in _entries(guardian, channel)]
    connection = sqlite3.connect(tmp_path / "store" / tenant_file_name(TENANT))
    connection.execute("DROP TRIGGER entries_no_delete")  # an attacker with file access
    connection.execute("DELETE FROM entries WHERE seq = 1")
    connection.commit()
    connection.close()
    result = verify_session_chain(guardian.store, TENANT, channel.session_id)
    assert not result["ok"]
    assert check_published_heads(published, published)["ok"]
    assert not check_published_heads(published[:1] + published[2:], published)["ok"]
    assert not check_published_heads(published, list(reversed(published)))["ok"]
