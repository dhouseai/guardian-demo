# component: shared_acs_client
# role: acs_client_guarded_turn_facade
# consumes: guardian/shared/acs_client (config, transport, channel, decisions, classes, audit,
#           budget, provenance, payloads, agbom, guard_steps), guardian/shared/acs/keyring.py
# produces: TurnGuard, guarded_turn, replay_turn, check_acs_configuration
# db_role: append_only_jsonl (the HERA decision record)

"""The guarded turn: one ACS session per HERA turn (AD-5), opened before any
protected step and ended after the last (F16-T06 to T11).

`guarded_turn(...)` (a context manager) opens it in this order, each step
fail-closed: the handshake (C-01, before any hook); sessionStart with the
identity and Intent (C-14, C-34); agbom/snapshot (ACS-Inspect: before
content); turnStart with a fresh turn_id (C-21). The pipeline then calls the
steps (guard_steps) and `finish`: turnEnd (its `step_count` the turn's own
entries, turn-end.json) and sessionEnd (with the client's final chain head),
the session's last exchanges, which a writing caller sends after its commit
point and before its first write (query_pipeline), so their failure still
withholds the answer with nothing written, and a client gone after the
commit can't leave a `completed` chain over a turn that wrote nothing
(review §I.20.13 R2-2). A caller that hasn't finished is finished on a clean
exit.

On any exception, `abort` (best effort, every failure ignored): turnEnd for
an open turn (none if turnStart was refused: that turn never opened), then
sessionEnd, each attempted on its own, so an ended turn can't strand its
session (review finding 2). A cancelled turn (P4-S3) closes the same way
(`interrupted`, `cancelled`) without the cancelled token, under one request
timeout each, releasing the Guardian's session at once (review finding 1).
A turn whose handshake failed, or whose Guardian gave no usable decision,
sends nothing more: the Guardian reclaims or expires that session itself.
A caller's misuse (a step after the end, an unknown write) is no such
failure: the Guardian still answers, so its turn and session are ended.

G-5 (S2-04a, CT-54): `state` is "open" until `finish` starts
("finishing", then "finished" once it completes) or `abort` starts
("aborted", whatever it then sends; a failed finish aborts itself, and only
the first abort of a turn sends anything). Every
step checks it first, so a step after the end raises
GuardConfigError("step_after_turn_end") with no request and no effect;
`finish` is quiet after `finish` and raises after an abort or a failed
finish. `query` starts as None (G-10).

`replay_turn` is one replay in its own session: today's guarded_replay and
the step-gate plug-in's replay both run it (RP-1 to RP-4).

The worker model enters the AgBOM only when the turn calls it (review
finding 4): the snapshot lists what every turn uses, and the worker hop
first resolves the model from the host and adds it and the `summarize` tool
with agbom/changed (`component_added`), decided before the model call.

Every step is classified before it is sent (classes.classify: unknown is
denied) and its decision applied (decisions.apply_decision: DENY, ASK and
an expired DEFER raise GuardDenied; MODIFY returns the modified payload).

`check_acs_configuration` is query_api's startup check ("refuse invalid or
unexpected transport configuration at startup"): it raises unless the
client configuration and keyring are valid, so the API doesn't start
misconfigured. It sends nothing: whether the Guardian answers is decided per
turn (a ping isn't evidence of enforcement, §13).

The Keyring object is one per path for the process, so a key's IKM
fingerprint pin (keyring.py) lasts across turns; so is the AuditLog
(audit.audit_log), so concurrent turns share its lock."""

import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from guardian.shared.acs.identifiers import format_timestamp
from guardian.shared.acs.keyring import Keyring, KeyringError
from guardian.shared.acs_client import payloads
from guardian.shared.acs_client.agbom import added_payload, build_agbom, resolve_worker
from guardian.shared.acs_client.audit import audit_log
from guardian.shared.acs_client.budget import TurnBudget
from guardian.shared.acs_client.channel import GuardedSession
from guardian.shared.acs_client.classes import classify
from guardian.shared.acs_client.config import AGENT_ID, PATH, load_client_config
from guardian.shared.acs_client.decisions import apply_decision
from guardian.shared.acs_client.errors import GuardConfigError, GuardDenied, GuardUnavailable
from guardian.shared.acs_client.guard_steps import TurnSteps
from guardian.shared.acs_client.provenance import ProvenanceFactory
from guardian.shared.acs_client.transport import HttpTransport
from guardian.shared.request_cancel import RequestCancelled

_KEYRINGS: dict = {}
_KEYRINGS_LOCK = threading.Lock()
_MISUSE = ("step_after_turn_end", "write_descriptor_unknown")  # raised before any request


def _keyring(config) -> Keyring:
    """One Keyring per (path, shared group, owner): its pins live as long as the process."""
    key = (str(config.keyring_path), config.keyring_group, config.keyring_owner)
    with _KEYRINGS_LOCK:
        found = _KEYRINGS.get(key)
        if found is None:
            try:
                found = _KEYRINGS[key] = Keyring(
                    config.keyring_path, shared_group=config.keyring_group,
                    owner=config.keyring_owner)
            except KeyringError:
                raise GuardConfigError("keyring_unusable") from None
        return found


def check_acs_configuration() -> None:
    config = load_client_config()
    try:
        _keyring(config).active()
    except KeyringError:
        raise GuardConfigError("keyring_unusable") from None


class TurnGuard(TurnSteps):
    def __init__(self, channel: GuardedSession, *, user_id: str, hera_session_id: str,
                 authenticated: bool, cancel):
        self._channel, self._cancel = channel, cancel
        self.tenant_id, self.user_id = channel.tenant_id, user_id
        self.hera_session_id, self.authenticated = hera_session_id, authenticated
        self._factory = ProvenanceFactory()
        self._steps = self._turn_steps = 0
        self.turn_id = None
        self.ended = False
        self.state = "open"
        self.query = None
        self._worker = None
        self.worker_query = None
        self.memory_context, self._memory_prov = "", None
        self._query_prov = self._answer_prov = None
        self._result_provs: list = []
        self._last_request_id = None

    def _decide(self, name: str, payload: dict, *, modifiable: bool = True,
                turn: bool = True, closing: bool = False) -> dict:
        operation = classify(name)
        decision = self._channel.step(operation, payload,
                                      turn_id=self.turn_id if turn else None, closing=closing)
        self._steps += 1
        if turn and name not in ("turn.start", "turn.end"):
            self._turn_steps += 1  # turn-end.json: between turnStart and turnEnd, exclusive
        self._last_request_id = decision.request_id
        try:
            if decision.decision == "modify" and not modifiable:
                raise GuardDenied("modify_not_applicable", method=operation.method)
            return apply_decision(decision, payload, method=operation.method,
                                  budget=self._channel.budget, cancel=self._cancel)
        except GuardDenied as exc:
            if decision.decision != "deny":  # the client's own refusal (S-04)
                self._channel.note_refusal(operation, exc.reason, decision.request_id)
            raise

    def _start(self, *, permitted_tools, worker: bool, replay: bool) -> None:
        channel = self._channel
        channel.handshake()
        parser = self._factory.new("user_input", "hera:jwt-capability-scope")
        capabilities = payloads.intent_capabilities(
            tenant_id=self.tenant_id, user_id=self.user_id,
            hera_session_id=self.hera_session_id, authenticated=self.authenticated,
            permitted_tools=permitted_tools, worker=worker, replay=replay)
        self._decide("session.start", payloads.session_start(
            user_id=self.user_id, tenant_id=self.tenant_id,
            hera_session_id=self.hera_session_id, authenticated=self.authenticated,
            capabilities=capabilities, parser_provenance=parser), modifiable=False, turn=False)
        document = build_agbom(agent_id=channel.agent_id, authenticated=self.authenticated,
                               worker=None, factory=self._factory,
                               generated_at=format_timestamp(datetime.now(timezone.utc)))
        self._decide("agbom.snapshot", {"agbom": document, "trigger": "session_start"},
                     modifiable=False, turn=False)
        self.turn_id = f"turn-{uuid.uuid4()}"
        try:
            self._decide("turn.start", payloads.turn_start(
                self.turn_id, "external_event" if replay else "user_message"), modifiable=False)
        except BaseException:
            self.turn_id = None  # the turn never opened: no turnEnd for it
            raise

    def _add_worker(self) -> None:
        """The worker model as the host resolves it now, added to the AgBOM
        (agbom/changed, decided) before the model call needs it in there."""
        if self._worker is None:
            worker = resolve_worker(self._factory)
            self._decide("agbom.change", added_payload(worker, self._factory), modifiable=False)
            self._worker = worker

    def finish(self) -> None:
        if self.state == "finished":
            return
        self._check_open("finish")
        self.state = "finishing"  # closed from here: a failed finish is never reopened
        try:
            self._decide("turn.end", payloads.turn_end(self.turn_id, "completed",
                                                       self._turn_steps), modifiable=False)
            self.turn_id = None
            self._end_session("completed")
        except BaseException as exc:
            self.abort(exc)  # now, even if the caller goes on past the error
            raise
        self.state = "finished"

    def _end_session(self, reason: str, *, closing: bool = False) -> None:
        self.ended = True  # one sessionEnd per session: the Guardian ends it on any answer
        final = self._channel.head if self._channel.head_known else None
        self._decide("session.end", payloads.session_end(reason, final, self._steps),
                     modifiable=False, turn=False, closing=closing)

    def abort(self, exc: BaseException) -> None:
        if self.state == "aborted":
            return  # once per turn: the first error decides what is sent
        if self.state != "finished":
            self.state = "aborted"
        no_decision = isinstance(exc, GuardUnavailable) and exc.reason not in _MISUSE
        if self.ended or self._channel.hello is None or no_decision:
            return
        cancelled = isinstance(exc, RequestCancelled) or \
            (self._cancel is not None and self._cancel.cancelled)
        outcome, reason = ("interrupted", "cancelled") if cancelled else (
            "deferred" if getattr(exc, "reason", "") == "defer_expired" else "error", "error")
        if self.turn_id is not None:
            try:
                self._decide("turn.end", payloads.turn_end(self.turn_id, outcome,
                                                           self._turn_steps),
                             modifiable=False, closing=cancelled)
            except Exception:  # best effort; the session is still ended below
                pass
            self.turn_id = None
        try:
            self._end_session(reason, closing=cancelled)
        except Exception:  # best effort: the Guardian reclaims or expires it
            pass


@contextmanager
def guarded_turn(*, tenant_id: str, user_id: str, hera_session_id: str, authenticated: bool,
                 permitted_tools, worker: bool, cancel=None, replay: bool = False):
    config = load_client_config()
    channel = GuardedSession(
        transport=HttpTransport(config.port, PATH), keyring=_keyring(config),
        tenant_id=tenant_id, user_context=payloads.user_context(user_id, authenticated),
        audit=audit_log(config.audit_dir),
        budget=TurnBudget(config.turn_budget_ms, config.request_timeout_ms), cancel=cancel,
        agent_id=AGENT_ID)
    guard = TurnGuard(channel, user_id=user_id, hera_session_id=hera_session_id,
                      authenticated=authenticated, cancel=cancel)
    try:
        guard._start(permitted_tools=permitted_tools, worker=worker, replay=replay)
        yield guard
        guard.finish()
    except BaseException as exc:
        guard.abort(exc)
        raise


def replay_turn(*, tenant_id: str, user_id: str, hera_session_id: str, cursor: str, read):
    """One replay in its own ACS session (only authenticated callers replay)."""
    with guarded_turn(tenant_id=tenant_id, user_id=user_id, hera_session_id=hera_session_id,
                      authenticated=True, permitted_tools=(), worker=False,
                      replay=True) as guard:
        return guard.replay(cursor, read)
