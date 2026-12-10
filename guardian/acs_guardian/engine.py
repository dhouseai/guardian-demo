# component: acs_guardian
# role: acs_guardian_decision_engine
# consumes: guardian/acs_guardian (store, context, entries, policy_*, trace, bundle),
#           guardian/shared/acs
# produces: PolicyEngine
# db_role: sqlite_wal_append_only (through ChainStore)

"""The Guardian's decision engine (F16-T05) and chain writer (T04, T16): the
`hook_handler` GuardianCore calls for every admitted hook, and the lifecycle
GuardianCore calls around the handshake.

**Per hook** (under the session's lock; any AcsError is a JSON-RPC error,
never an allow):
1. the request's `params.tenant_id` is the session's (`session.tenant_mismatch`,
   -32000); a `metadata.session_state.chain_hash` the client sends must be
   the Guardian's head (`chain_mismatch.head`, -32007, §8.6 cross-check);
2. the payload validates against the strict pinned schema (C-13; ACS-
   Provenance: every data-bearing field carries provenance), else -32602;
3. the rules decide (§6.2 composition; first non-allow wins, MODIFY only if
   all else allows): order, identity and Intent at sessionStart, provenance
   consistency, IBAC capability and ingestion gates, information flow,
   inventory, model identity, sessionEnd's final_chain_hash, redaction;
4. ASK is never returned (§9.2; AD-6: no approver): a recoverable one becomes
   DEFER with `timeout_decision: deny`, any other DENY `approver_unavailable`.
   DEFERs are bounded per session (§6): past `max_defers_per_session`, DENY;
5. the ContextEntry is appended and synced (store), denials included, before
   the answer exists; a failed write is -32603, never an unchained decision;
6. only an allowed (or modified) step changes session state: Intent and
   identity, the AgBOM, the open turn, authorised tools, provenance lineage;
7. the response carries `chain_hash` (§8.6), policy references, reason codes,
   cited provenance, evaluator metadata; GuardianCore signs it;
8. trace events are queued (never blocking, FC13); sessionEnd seals the chain
   and ends the session.

**Lifecycle.** `prepare` (before the ServerHello is signed) requires a valid
`params.tenant_id` (U-4), expires idle sessions and, with the table at
`capacity`, reclaims the least recently active one idle past the bundle's
`reclaim_idle_s`; `established` opens the session's store row and context
and runs the established callbacks (the key binding's pin); if one fails,
the session ends again as `setup_failed` (R2-4). Ending a session
(sessionEnd, expiry, reclaim) runs the ended callbacks (GuardianCore's
table, the binding's unpin)."""

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable

from guardian.acs_guardian.bundle import BundleConfig
from guardian.acs_guardian.context import ProvenanceFault, SessionContext
from guardian.acs_guardian.entries import build_entry, provenance_objects, provenance_summary
from guardian.acs_guardian.policy_content import check_content
from guardian.acs_guardian.policy_flow import check_flow, check_provenance
from guardian.acs_guardian.policy_ibac import (
    check_capability,
    check_ingestion,
    check_session_start,
    intent_of,
)
from guardian.acs_guardian.policy_inspect import check_inventory, check_model_steps, next_agbom
from guardian.acs_guardian.policy_order import check_order
from guardian.acs_guardian.store import ChainStore, StoreError
from guardian.acs_guardian.trace import NullTrace, step_events
from guardian.acs_guardian.verdict import Step, Verdict, decision_response, deny
from guardian.shared.acs.errors import AcsError
from guardian.shared.acs.hooks import validate_hook_payload
from guardian.shared.acs.identifiers import format_timestamp

logger = logging.getLogger(__name__)
_AGBOM = ("agbom/snapshot", "agbom/changed")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PolicyEngine:
    def __init__(self, store: ChainStore, bundle: BundleConfig, *, inspect: bool,
                 trace=None, clock: Callable[[], datetime] = _now, capacity: int | None = None):
        self._store, self._bundle, self._inspect = store, bundle, inspect
        self.capacity = capacity
        self._trace = trace or NullTrace()
        self._clock = clock
        self._contexts: dict[str, SessionContext] = {}
        self._lock = threading.Lock()
        self.on_established: list = []
        self.on_ended: list = []

    # -- lifecycle (GuardianCore) -------------------------------------------------
    def prepare(self, params: dict, session_id: str) -> None:
        tenant = params.get("tenant_id")
        if not self._store.accepts_tenant(tenant):
            raise AcsError("session.tenant_required")
        self.sweep()
        self._reclaim()

    def established(self, session, key_id: str, params: dict) -> None:
        tenant = params["tenant_id"]
        try:
            self._store.open_session(tenant, session.session_id, key_id,
                                     format_timestamp(self._clock()))
        except StoreError as exc:
            raise AcsError("internal.store_unavailable") from exc
        ctx = SessionContext(session.session_id, tenant, key_id)
        with self._lock:
            self._contexts[session.session_id] = ctx
        try:
            for callback in self.on_established:
                callback(session.session_id, key_id)
        except Exception:  # R2-4: no context, open row or pin outlives a failed setup
            self._end(ctx, "setup_failed")
            raise

    def sweep(self) -> None:
        """End sessions idle past the bundle's timeout (an abandoned turn)."""
        cutoff = time.monotonic() - self._bundle.session_idle_timeout_s
        with self._lock:
            idle = [c for c in self._contexts.values() if c.last_seen < cutoff]
        for ctx in idle:
            self._end_if_idle(ctx, "expired")

    def _reclaim(self) -> None:
        """With the table full, end the least recently active session idle
        past `reclaim_idle_s` (one per handshake): an abandoned turn's."""
        cutoff = time.monotonic() - self._bundle.reclaim_idle_s
        with self._lock:
            full = self.capacity is not None and len(self._contexts) >= self.capacity
            idle = sorted((c for c in self._contexts.values() if full and c.last_seen < cutoff),
                          key=lambda c: c.last_seen)
        any(self._end_if_idle(ctx, "reclaimed") for ctx in idle)  # stops at the first

    def _end_if_idle(self, ctx: SessionContext, status: str) -> bool:
        if not ctx.lock.acquire(blocking=False):  # a hook is being decided: not idle
            return False
        try:
            self._end(ctx, status)
        finally:
            ctx.lock.release()
        return True

    def _end(self, ctx: SessionContext, status: str) -> None:
        with self._lock:
            if self._contexts.pop(ctx.session_id, None) is None:
                return
        try:
            self._store.close_session(ctx.tenant_id, ctx.session_id, status,
                                      format_timestamp(self._clock()))
        except StoreError:
            logger.error("ACS session %s: closing its store row failed", ctx.session_id)
        for callback in self.on_ended:
            callback(ctx.session_id)

    # -- hooks (GuardianCore's hook_handler) --------------------------------------
    def handle(self, accepted) -> dict:
        request = accepted.request.validated
        ctx = self._contexts.get(accepted.session.session_id)
        if ctx is None:
            raise AcsError("capability.no_session")
        with ctx.lock:
            if self._contexts.get(ctx.session_id) is not ctx:
                raise AcsError("capability.no_session")
            ctx.touch()
            return self._decide(ctx, request)

    def _decide(self, ctx: SessionContext, request: dict) -> dict:
        started = time.monotonic()
        params, method = request["params"], request["method"]
        if params.get("tenant_id") != ctx.tenant_id:
            raise AcsError("session.tenant_mismatch")
        claimed = (params["metadata"].get("session_state") or {}).get("chain_hash")
        if claimed is not None and claimed != ctx.head:
            raise AcsError("chain_mismatch.head")
        payload = params["payload"]
        validate_hook_payload(method, payload, strict=True)
        provenance = tuple(provenance_objects(payload))
        fault = None
        try:
            pending = ctx.graph.check(provenance)
        except ProvenanceFault as found:
            pending, fault = {}, found
        step = Step(method, params["request_id"].lower(), params, payload, ctx, self._bundle,
                    provenance, pending)
        verdict, document = self._evaluate(step, fault)
        verdict = self._substitute(ctx, verdict)
        decision = "allow" if verdict is None else verdict.decision
        committed = decision in ("allow", "modify")
        head = self._append(step, decision, document if committed else None)
        if committed:
            self._commit(step, document)
        response = decision_response(request, verdict, head, started, self._bundle)
        self._emit(step, decision, verdict, head)
        if method == "steps/sessionEnd":
            self._end(ctx, "sealed" if decision == "allow" else "sealed_mismatch")
        return response

    def _evaluate(self, step: Step, fault) -> tuple[Verdict | None, dict | None]:
        found = check_order(step, inspect=self._inspect)
        if found is None and step.method == "steps/sessionStart":
            found = check_session_start(step)
        found = found or check_provenance(step, fault) or check_capability(step) \
            or check_ingestion(step) or check_flow(step)
        document = None
        if found is None and step.method in _AGBOM:
            document, found = next_agbom(step)
            found = found or check_inventory(step, document)
        found = found or check_model_steps(step)
        if found is None and step.method == "steps/sessionEnd":
            final = step.payload.get("final_chain_hash")
            if final is not None and final != step.ctx.head:
                found = deny("chain", "final-chain-hash", "the client's final chain head "
                             "differs from the Guardian's", "chain_mismatch")
        return (found if found is not None else check_content(step)), document

    def _substitute(self, ctx: SessionContext, verdict: Verdict | None) -> Verdict | None:
        if verdict is None or verdict.decision != "ask":
            return verdict
        codes = ("approver_unavailable", *verdict.reason_codes)
        if not verdict.recoverable:
            return deny(verdict.paradigm, verdict.rule_id, verdict.reasoning, *codes,
                        cited=verdict.cited)
        if ctx.defers >= self._bundle.max_defers_per_session:
            return deny(verdict.paradigm, "defer-limit", "this session has deferred too often",
                        "defer_limit", *codes, cited=verdict.cited)
        ctx.defers += 1
        return Verdict("defer", verdict.paradigm, verdict.rule_id, verdict.reasoning, codes,
                       verdict.cited)

    def _append(self, step: Step, decision: str, agbom: dict | None) -> str:
        """Chain the step; an allowed AgBOM step's document is stored in the
        same transaction (R2-5: never an `allow` entry without its AgBOM)."""
        ctx = step.ctx
        summary = provenance_summary(list(step.provenance), step.request_id,
                                     lambda pid: ctx.graph.depth(pid, step.pending))

        def build(previous, seq):
            return build_entry(seq=seq, params=step.params, method=step.method,
                               timestamp=format_timestamp(self._clock()), summary=summary,
                               previous_hash=previous)
        try:
            _, head = self._store.append(ctx.tenant_id, ctx.session_id, build, decision,
                                         agbom=agbom)
        except StoreError as exc:
            logger.error("ACS chain write failed for %s: %s", ctx.session_id, exc)
            raise AcsError("internal.chain_write_failed") from exc
        ctx.head = head
        return head

    def _commit(self, step: Step, document) -> None:
        ctx, payload = step.ctx, step.payload
        if step.method == "steps/sessionStart":
            platform = payload["platform_context"]
            ctx.started, ctx.intent = True, intent_of(payload)
            ctx.user_id = payload["user_identity"]["user_id"]
            ctx.hera_session_id, ctx.authenticated = (platform["hera_session_id"],
                                                      platform["authenticated"])
        elif step.method in _AGBOM:  # already stored with its entry (_append)
            ctx.agbom = document
        elif step.method == "steps/turnStart":
            ctx.open_turn, ctx.authorised = payload["turn_id"], {}
        elif step.method == "steps/turnEnd":
            ctx.open_turn, ctx.authorised = None, {}
        elif step.method == "steps/toolCallRequest":
            ctx.authorised[payload["tool"]["name"]] = step.request_id
        ctx.graph.add(step.pending)

    def _emit(self, step: Step, decision: str, verdict: Verdict | None, head: str) -> None:
        try:
            self._trace.emit(step_events(
                method=step.method, request_id=step.request_id, metadata=step.metadata,
                payload=step.payload, decision=decision,
                reasoning=verdict.reasoning if verdict else None,
                reason_codes=verdict.reason_codes if verdict else (),
                provenance=list(step.provenance),
                depth_of=lambda pid: step.ctx.graph.depth(pid, step.pending), chain_hash=head,
                policy=f"{self._bundle.policy_id}/{self._bundle.policy_version}"))
        except Exception as exc:  # trace never touches enforcement (FC13)
            logger.warning("ACS trace event build failed: %s", type(exc).__name__)
