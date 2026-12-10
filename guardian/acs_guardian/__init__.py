# component: acs_guardian
# role: acs_guardian_protocol_core_package
# consumes: guardian/shared/acs
# produces: none
# db_role: none

"""HERA's in-house ACS v0.1.0 Guardian (P4-SEC F16-T03; AD-1: a separate
process). This package is the protocol and integrity core: bytes in, bytes
out (AD-2 constraint 7), with no transport, policy engine or chain store.

Modules: config (GuardianConfig), core (GuardianCore.handle, the entry
point), admission (signature, session-to-key binding and skew checks),
handshake (ClientHello to a signed ServerHello, AD-10 option (b)), ping
(system/ping), sessions (established sessions and per-session replay state)
and replies (error and signed responses, wire bytes).

Not here: the HTTP listener on 127.0.0.1 (AD-2), the chain store and
chain_hash (T04), the decision engine (T05), key provisioning and the real
session-to-key binding (T12). Record: decomposition §I.19."""
