# component: browser
# role: browser_guardian_and_step_sequence
# consumes: guardian/acs_guardian (assembly, policy_file, store, trace),
#           guardian/browser (keyring, signer)
# produces: build_browser_guardian, run_sequence, timer_resolution, AGENT_ID, TIMING_SCOPE
# db_role: sqlite_wal_append_only (through ChainStore)

"""The browser mode's entry point (D-3b): a Guardian with no server, no
trace thread, no signals and no keyring file, and a scripted agent that runs
a whole step sequence through it.

**The Guardian** is server mode's, wired by the same `wire_guardian`: the
same protocol configuration, policy engine, chain store, session binding and
callbacks. Only the inputs differ: the policy is a document (a dict, read
by `policy_from_document` with the policy file's own checks), the keyring is
a DemoKeyring, and the trace is NullTrace.

**The sequence** (the step encoding, U-3) is plain JSON-able data:

    {"tenant_id": "...", "agent_id": "..." (optional),
     "user_context": {"user_id": "...", "authentication_method": "..."},
     "intent": {"parsed": [...], "parser_provenance": {...}, "scope_mode": "...",
                "raw": "..." (optional)},
     "platform_context": {...} (optional),
     "steps": [{"method": "steps/...", "payload": {...}, "turn_id": "..." (optional),
                "request_id": "<lowercase UUID>" (optional), "note": "..." (optional)},
               ...]}

The handshake is always sent first. A sessionStart is built from `intent`,
`user_context` and `platform_context` unless the first step is one, and a
sessionEnd (`final_chain_hash` the last verified head) is sent last unless
the last step is one. Every given payload, and the Intent, provenance
labels included, is sent unchanged: a mislabelled or wrong one reaches the
Guardian as given, which is what a test of the Guardian's limits needs. A
step gives its own `request_id` when a later step cites it (a toolCallResult's
`request_id_ref`); otherwise a fresh one is made.

**The result** has one entry per step (the handshake and any added step
included): the method, the step's note, the outcome (`decision`, `error` or
`refused`, signer.py, or `not_sent`), the verified reply's decision,
`policy_references`, `reason_codes` and `chain_hash`, and `handle_s`, the
time `GuardianCore.handle` took, from `time.perf_counter()`. The reply's own
`evaluation_duration_ms` is a whole number of milliseconds and mostly reads
0, so it isn't used. `timer_resolution_s` is the smallest non-zero gap
between successive `perf_counter()` readings; a browser coarsens the clock
behind it, so a timing is only as fine as that figure.

A step is `not_sent`, with a `reason`, when the envelope builder refuses it
(the builder's reason, such as `internal.build_invalid` for a request_id that
isn't a lowercase UUID; the run goes on, as nothing reached the Guardian), or
when an earlier step was refused (`stopped_after_refusal`) or the handshake
gave no decision (`stopped_after_handshake`): the real client stops there
too, so no later step is sent and no sessionEnd is added.

**The exchange.** An `exchange` is called as `exchange(body, handle)`, with
`handle` the Guardian's own; a tamper or a fault injection calls it and
changes what goes in or comes back. An `exchange` that raises is a refusal,
`exchange_failed`, as a failed transport is in the client. A Guardian crash
is never a refusal: an exception raised inside `handle` propagates, with or
without an `exchange`, even if the `exchange` caught it or raised another."""

import time
from datetime import datetime, timezone
from typing import Callable, Optional

from guardian.acs_guardian.assembly import Guardian, protocol_values, wire_guardian
from guardian.acs_guardian.config import DEFAULT_MAX_SESSIONS
from guardian.acs_guardian.policy_file import policy_from_document
from guardian.acs_guardian.store import ChainStore
from guardian.acs_guardian.trace import NullTrace
from guardian.browser.keyring import DemoKeyring
from guardian.browser.signer import ScriptedAgent
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.reply_checks import HANDSHAKE, client_hello

AGENT_ID = "guardian-demo-agent"
TIMING_SCOPE = ("GuardianCore.handle only: building, signing and checking each request and "
                "reply are outside the timed span")
SESSION_START, SESSION_END = "steps/sessionStart", "steps/sessionEnd"
_RESOLUTION_SAMPLES = 10_000


def build_browser_guardian(policy: dict, *, store_dir, keyring: Optional[DemoKeyring] = None,
                           clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                           timeout_default_ms: int = 2_000,
                           max_sessions: int = DEFAULT_MAX_SESSIONS) -> Guardian:
    """`policy` is a guardian-policy-v1 or -v2 document; `store_dir` an absolute
    folder outside the repository (ChainStore's rules). A fresh DemoKeyring is
    generated unless one is given."""
    bundle = policy_from_document(policy)
    keyring = keyring or DemoKeyring.generate()
    store = ChainStore(store_dir)
    config = protocol_values(timeout_default_ms=timeout_default_ms, max_sessions=max_sessions)
    return wire_guardian(config, bundle, store=store, keyring=keyring, make_trace=NullTrace,
                         clock=clock, capacity=max_sessions)


def timer_resolution(samples: int = _RESOLUTION_SAMPLES) -> Optional[float]:
    """The smallest non-zero gap between successive perf_counter() readings, in
    seconds; None if the clock never moved."""
    smallest, last = None, time.perf_counter()
    for _ in range(samples):
        now = time.perf_counter()
        if now != last and (smallest is None or now - last < smallest):
            smallest = now - last
        last = now
    return smallest


def _session_start(sequence: dict) -> dict:
    user = sequence["user_context"]
    intent = {"raw": "scripted demo intent", **sequence["intent"]}
    platform = sequence.get("platform_context") or {
        "hera_tenant_id": sequence["tenant_id"], "hera_session_id": "demo-session",
        "authenticated": user.get("authentication_method", "none") != "none"}
    return {"method": SESSION_START, "note": "added: sessionStart from the sequence's intent",
            "payload": {"user_identity": user, "policy_mode": "strict", "intent": intent,
                        "platform_context": platform}}


def _session_end(head: Optional[str], step_count: int) -> dict:
    payload = {"reason": "completed", "summary": {"outcome": "completed",
                                                   "step_count": step_count}}
    if head is not None:
        payload["final_chain_hash"] = head
    return {"method": SESSION_END, "note": "added: sessionEnd", "payload": payload}


Exchange = Callable[[bytes, Callable[[bytes], bytes]], bytes]


def run_sequence(guardian: Guardian, sequence: dict, *,
                 exchange: Optional[Exchange] = None) -> dict:
    """Run `sequence` (the module docstring's encoding) through the Guardian.
    `exchange(body, handle)` stands between the agent and the Guardian, for
    example to show the agent refusing an altered reply; it is what gets timed."""
    crashes: list = []

    def handle(body: bytes) -> bytes:
        try:
            return guardian.core.handle(body)
        except Exception as exc:
            crashes.append(exc)
            raise

    agent = ScriptedAgent(guardian.keyring, tenant_id=sequence["tenant_id"],
                          agent_id=sequence.get("agent_id", AGENT_ID),
                          user_context=sequence["user_context"])
    steps = list(sequence["steps"])
    if not steps or steps[0]["method"] != SESSION_START:
        steps.insert(0, _session_start(sequence))
    add_end = steps[-1]["method"] != SESSION_END

    def send(step: dict) -> dict:
        entry = {"method": step["method"], "note": step.get("note")}
        if stopped:
            return {**entry, "outcome": "not_sent", "reason": stopped[0]}
        try:
            request = agent.request(step["method"], step["payload"], step.get("turn_id"),
                                    step.get("request_id"))
        except AcsError as exc:
            return {**entry, "outcome": "not_sent", "reason": exc.reason}
        body = agent.body(request)
        started = time.perf_counter()
        try:
            raw, failed = (handle(body) if exchange is None else exchange(body, handle)), False
        except Exception:  # noqa: BLE001 - a failed exchange is a refusal, as in the client
            raw, failed = None, True
        elapsed = time.perf_counter() - started
        if crashes:  # the Guardian itself failed, caught or not: a bug, never a refusal
            raise crashes[0]
        outcome = agent.refused("exchange_failed") if failed else agent.check(request, raw)
        if outcome["outcome"] == "refused":
            stopped.append("stopped_after_refusal")
        return {**entry, **outcome, "handle_s": elapsed}

    stopped: list = []
    results = [send({"method": HANDSHAKE, "note": "added: handshake",
                     "payload": client_hello()})]
    if not stopped and results[0]["outcome"] != "decision":
        stopped.append("stopped_after_handshake")
    results += [send(step) for step in steps]
    if add_end and not stopped:
        sent = sum(r["outcome"] != "not_sent" for r in results[1:])
        results.append(send(_session_end(agent.head, sent)))
    return {"session_id": agent.session_id, "key_id": agent.key_id,
            "timer_resolution_s": timer_resolution(), "timing_scope": TIMING_SCOPE,
            "results": results}

