# component: shared_acs_client
# role: acs_observed_agent_client_package
# consumes: guardian/shared/acs
# produces: none
# db_role: none

"""HERA's ACS v0.1.0 Observed-Agent side (P4-SEC F16-T06 to T11, T13 to T15):
the client every protected step of a HERA turn goes through before it runs.

Modules: config (the client's out-of-band configuration, checked strictly),
transport (HTTP to 127.0.0.1 with a total deadline and cancellation), budget
(the turn's cumulative Guardian budget), channel (one ACS session: handshake,
signed steps, response verification), decisions (applying ALLOW, DENY,
MODIFY, ASK, DEFER), classes (the HERA failure-policy registry, T08), audit
(HERA's own decision record, T08), provenance and payloads (hook payloads
with deterministic provenance, T15), agbom (the runtime inventory and its
changes, T13/T14), guard (the turn facade the query pipeline calls) and
replay (the guarded reconnection replay).

Postures (Control Matrix §2, X-08): startup `refuse` (no session starts
without a valid, signed handshake) and `on_decision_failure: deny` (no
step proceeds without a usable, verified decision)."""
