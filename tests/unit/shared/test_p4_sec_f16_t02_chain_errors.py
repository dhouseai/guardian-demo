# component: p4_security_test_suite
# role: acs_t02_chain_and_error_mapping_gate
# consumes: guardian/shared/acs/chain.py, guardian/shared/acs/errors.py
# produces: pytest_results
# db_role: none

"""F16-T02: ContextEntry entry_hash and chain recomputation (spec §9, C-32)
on synthetic entries, and the wire error mapping (spec §10, T02-4, OI-1)."""

import hashlib
import json

import pytest

from guardian.shared.acs.builders import build_error_response
from guardian.shared.acs.chain import compute_entry_hash, verify_chain
from guardian.shared.acs.envelope import parse_request
from guardian.shared.acs.errors import AcsError, wire_code, wire_error
from guardian.shared.acs.signing import sign_request, verify_request

SENTINEL = "SENTINEL-é-9f1c"


def _entry(n: int, **extra) -> dict:
    return {"entry_id": f"e{n}", "step_id": f"00000000-0000-4000-8000-00000000000{n}",
            "step_type": "steps/toolCallRequest", "timestamp": "2026-10-16T09:00:00Z", **extra}


def _chain(length: int) -> list:
    entries, head = [], None
    for n in range(length):
        entry = _entry(n) if head is None else _entry(n, previous_hash=head)
        entry["entry_hash"] = compute_entry_hash(entry, first_in_session=head is None)
        head = entry["entry_hash"]
        entries.append(entry)
    return entries


def test_entry_hash_follows_the_pinned_formula():
    first = _entry(0, previous_hash=None)
    content = b'{"entry_id":"e0","step_id":"00000000-0000-4000-8000-000000000000",' \
              b'"step_type":"steps/toolCallRequest","timestamp":"2026-10-16T09:00:00Z"}'
    assert compute_entry_hash(first, first_in_session=True) == hashlib.sha256(content).hexdigest()
    assert compute_entry_hash(_entry(0), first_in_session=True) == \
        hashlib.sha256(content).hexdigest()
    previous = "ab" * 32
    second = _entry(0, previous_hash=previous, entry_hash="00" * 32, x_unknown=1)
    content2 = content[:-1] + b',"x_unknown":1}'
    assert compute_entry_hash(second, first_in_session=False) == \
        hashlib.sha256(content2 + bytes.fromhex(previous)).hexdigest()


@pytest.mark.parametrize("entry,first,reason", [
    (_entry(1), False, "chain.missing_predecessor"),
    (_entry(1, previous_hash=None), False, "chain.missing_predecessor"),
    (_entry(1, previous_hash="AB" * 32), False, "chain.previous_hash_format"),
    (_entry(1, previous_hash=" " + "ab" * 32), False, "chain.previous_hash_format"),
    (_entry(1, previous_hash="ab" * 31 + "a\n"), False, "chain.previous_hash_format"),
    (_entry(1, previous_hash="ab" * 32), True, "chain.unexpected_predecessor"),
    (_entry(1, big=2**53), True, "chain.canonicalisation_failed"),
    ([], True, "chain.malformed_entry"),
])
def test_entry_hash_refusals(entry, first, reason):
    with pytest.raises(AcsError) as caught:
        compute_entry_hash(entry, first_in_session=first)
    assert caught.value.reason == reason


def test_chain_recomputes_and_detects_changes():
    entries = _chain(4)
    assert verify_chain(entries) == entries[-1]["entry_hash"]
    assert verify_chain([]) is None
    tampered = json.loads(json.dumps(entries))
    tampered[2]["step_type"] = "steps/toolCallResult"
    with pytest.raises(AcsError) as caught:
        verify_chain(tampered)
    assert caught.value.reason == "chain.entry_hash_mismatch"
    dropped = entries[:1] + entries[2:]
    with pytest.raises(AcsError) as caught:
        verify_chain(dropped)
    assert caught.value.reason == "chain.predecessor_mismatch"
    upper = json.loads(json.dumps(entries))
    upper[3]["entry_hash"] = upper[3]["entry_hash"].upper()
    with pytest.raises(AcsError) as caught:
        verify_chain(upper)
    assert caught.value.reason == "chain.entry_hash_format"
    no_prev = json.loads(json.dumps(entries))
    del no_prev[1]["previous_hash"]
    with pytest.raises(AcsError) as caught:
        verify_chain(no_prev)
    assert caught.value.reason == "chain.missing_predecessor"
    with pytest.raises(TypeError):
        compute_entry_hash(entries[0], first_in_session=1)


@pytest.mark.parametrize("reason,code", [
    ("parse.invalid_utf8", -32700), ("parse.duplicate_member", -32700),
    ("parse.too_deep", -32700), ("envelope.batch", -32600), ("envelope.schema", -32600),
    ("envelope.lone_surrogate", -32600), ("params.schema", -32602),
    ("params.timestamp_format", -32602), ("params.integer_range", -32602),
    ("payload.schema", -32602), ("sig.unsupported_algorithm", -32004),
    ("sig.malformed_object", -32004), ("sig.tag_mismatch", -32004),
    ("sig.unknown_key_id", -32004), ("canon.type", -32603), ("chain.missing_predecessor", -32603),
    ("internal.build_invalid", -32603), ("result.schema", -32603), ("unexpected", -32603),
])
def test_wire_mapping(reason, code):
    assert wire_code(reason) == code
    assert set(wire_error(reason)) == {"code", "message"}


@pytest.mark.parametrize("change", [
    lambda e: e["params"].update(timestamp=SENTINEL),
    lambda e: e["params"]["payload"].update(n=2**60),
    lambda e: e["params"]["metadata"].update(session_id=SENTINEL),
    lambda e: e.update(method=SENTINEL),
])
def test_wire_errors_never_carry_input(change):
    envelope = {"jsonrpc": "2.0", "id": "r1", "method": "steps/userMessage", "params": {
        "acs_version": "0.1.0", "request_id": "00000000-0000-4000-8000-000000000001",
        "timestamp": "2026-10-16T09:00:00Z", "payload": {},
        "metadata": {"agent_id": "a", "session_id": "00000000-0000-4000-8000-0000000000a1"}}}
    change(envelope)
    with pytest.raises(AcsError) as caught:
        parse_request(json.dumps(envelope).encode(), max_bytes=1 << 16)
    reply = json.dumps(build_error_response(caught.value.reason,
                                            reply_id=caught.value.reply_id))
    assert "SENTINEL" not in reply and "1152921504606846976" not in reply
    assert "SENTINEL" not in str(caught.value)


def test_signature_failure_reply_carries_no_key_material():
    ikm = bytes(range(32))
    envelope = {"jsonrpc": "2.0", "id": 1, "method": "steps/userMessage", "params": {
        "acs_version": "0.1.0", "request_id": "00000000-0000-4000-8000-000000000001",
        "timestamp": "2026-10-16T09:00:00Z", "payload": {"secret": SENTINEL},
        "metadata": {"agent_id": "a", "session_id": "00000000-0000-4000-8000-0000000000a1"}}}
    signed = sign_request(envelope, key_id="k1", ikm=ikm)
    signed["params"]["payload"]["secret"] = "changed"
    result = verify_request(signed, resolver=lambda k: ikm)
    reply = json.dumps(build_error_response(result.reason, reply_id=1))
    assert reply == '{"jsonrpc": "2.0", "id": 1, "error": {"code": -32004, ' \
                    '"message": "SIGNATURE_INVALID"}}'
