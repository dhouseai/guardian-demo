# component: shared_acs
# role: acs_wire_primitives_package
# consumes: specification/acs/v0.1.0
# produces: none
# db_role: none

"""ACS v0.1.0 wire primitives (P4-SEC F16-T02), a pure library with no I/O
beyond reading the vendored schemas.

Specification: the T02 wire-primitives specification (private; see GLOSSARY.md).
Modules: strict_json (input decoding), domain (the I-JSON value domain),
canonical (the only caller of rfc8785), identifiers (UUIDs, timestamps),
schemas (offline validators), envelope and unknown_members (parsing, U-9),
builders, kdf (HKDF session keys), signing (HMAC-SHA256), chain (entry_hash)
and errors (internal reasons and the wire mapping)."""
