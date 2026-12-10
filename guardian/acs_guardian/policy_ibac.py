# component: acs_guardian
# role: acs_guardian_identity_and_ibac_rules
# consumes: guardian/acs_guardian/verdict.py, guardian/acs_guardian/bundle.py,
#           guardian/shared/acs/resources.py
# produces: check_session_start, intent_of, capability_of, check_capability, check_ingestion
# db_role: none

"""Identity binding and IBAC (F16-T05; C-34 under IBAC; pinned §8.4, §9.2).

**sessionStart** binds the session's identity and fixes its Intent:
- `user_identity.user_id` equals `metadata.user_context.user_id`;
- `platform_context` names the HERA tenant (equal to the tenant bound at the
  handshake), the HERA session and whether the caller authenticated; an
  anonymous caller is the user `anonymous` in the tenant `anonymous`;
- `policy_mode` is `strict`;
- `intent.parsed` is present, its `parser_provenance.origin` is
  `user_input` (§8.4: REQUIRED and MUST be user_input), and every
  capability's resource is inside this identity's scope
  (`resources.in_scope`): a session can't be opened for another tenant's or
  user's data. Once allowed, Intent never changes in the session (§8.4).

**Capabilities.** A toolCallRequest is (tool.name, operation,
arguments.resource.value); a memoryStore is (memory_store.name, operation,
metadata.resource). One outside Intent.parsed would be an ASK for an
intent extension in an approver-capable deployment; HERA's client has no
approver (AD-6), so §9.2 applies: DENY with `approver_unavailable` (there is
no recovery path inside a turn). A banned tool is a plain DENY.

**Ingestion gates.** knowledgeRetrieval and memoryContextRetrieval carry data
read by a tool; each needs an allowed request for that tool earlier in the
same turn (the turn's `authorised` map), as does a toolCallResult (and its
`request_id_ref`, when given, must be that request)."""

from typing import Optional

from guardian.acs_guardian.verdict import Step, Verdict, deny
from guardian.shared.acs.resources import in_scope

ANONYMOUS = "anonymous"


def _identity(step: Step) -> Optional[Verdict]:
    payload, ctx = step.payload, step.ctx
    user = (payload.get("user_identity") or {}).get("user_id")
    if not user or user != (step.metadata.get("user_context") or {}).get("user_id"):
        return deny("identity", "user-binding", "the session's user doesn't match its caller",
                    "identity_mismatch")
    platform = payload.get("platform_context") or {}
    authenticated = platform.get("authenticated")
    hera_session = platform.get("hera_session_id")
    if type(authenticated) is not bool or type(hera_session) is not str or not hera_session:
        return deny("identity", "platform-context", "the session context is missing",
                    "identity_mismatch")
    if platform.get("hera_tenant_id") != ctx.tenant_id:
        return deny("identity", "tenant-binding", "the session names another tenant",
                    "tenant_mismatch")
    if not authenticated and (user != ANONYMOUS or ctx.tenant_id != ANONYMOUS):
        return deny("identity", "anonymous-binding", "an anonymous session claims an identity",
                    "identity_mismatch")
    if payload.get("policy_mode") != "strict":
        return deny("identity", "policy-mode", "sessions run in strict mode",
                    "policy_mode_not_strict")
    return None


def intent_of(payload: dict) -> frozenset:
    parsed = payload["intent"]["parsed"]
    return frozenset((c.get("tool"), c.get("operation"), c.get("resource")) for c in parsed)


def check_session_start(step: Step) -> Optional[Verdict]:
    found = _identity(step)
    if found is not None:
        return found
    intent = step.payload.get("intent") or {}
    if not intent.get("parsed") or intent["parser_provenance"]["origin"] != "user_input":
        return deny("ibac", "intent-required", "IBAC needs a parsed Intent from user input",
                    "ibac_intent_missing")
    if intent.get("scope_mode") != "strict":
        return deny("ibac", "intent-scope-mode", "the Intent is strict", "ibac_intent_missing")
    platform = step.payload["platform_context"]
    for tool, operation, resource in intent_of(step.payload):
        if not tool or not operation or type(resource) is not str or not in_scope(
                resource, tenant_id=step.ctx.tenant_id, user_id=step.payload["user_identity"][
                    "user_id"], hera_session_id=platform["hera_session_id"],
                authenticated=platform["authenticated"]):
            return deny("ibac", "intent-scope", "the Intent names a resource outside the "
                        "caller's scope", "ibac_intent_out_of_scope")
    return None


def capability_of(step: Step) -> Optional[tuple]:
    payload = step.payload
    if step.method == "steps/toolCallRequest":
        resource = payload["arguments"].get("resource", {}).get("value")
        return payload["tool"]["name"], payload.get("operation"), resource
    if step.method == "steps/memoryStore":
        store = payload.get("memory_store") or {}
        return store.get("name"), payload.get("operation"), (payload.get("metadata") or {}).get(
            "resource")
    return None


def check_capability(step: Step) -> Optional[Verdict]:
    capability = capability_of(step)
    if capability is None:
        return None
    if capability[0] in step.bundle.banned_tools:
        return deny("ibac", "banned-tool", "this tool is banned", "banned_component")
    if capability not in step.ctx.intent:
        return deny("ibac", "intent-capability", "the action is outside the session's Intent and"
                    " this client has no approver", "approver_unavailable",
                    "ibac_intent_mismatch")
    return None


def check_ingestion(step: Step) -> Optional[Verdict]:
    authorised, ingestion = step.ctx.authorised, step.bundle.ingestion_tool
    if step.method in ingestion:
        if ingestion[step.method] not in authorised:
            return deny("ibac", "ingestion-request", "data arrived with no allowed request for "
                        "its tool in this turn", "ingestion_without_request")
    elif step.method == "steps/toolCallResult":
        request_id = authorised.get(step.payload["tool"]["name"])
        reference = step.payload.get("request_id_ref")
        if request_id is None or (reference is not None and reference.lower() != request_id):
            return deny("ibac", "result-request", "a tool result with no allowed request",
                        "ingestion_without_request")
    return None
