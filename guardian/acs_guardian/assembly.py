# component: acs_guardian
# role: acs_guardian_hera_deployment_assembly
# consumes: guardian/acs_guardian (core, engine, store, binding, trace, bundle),
#           guardian/shared/acs/keyring.py
# produces: DeploymentConfig, Guardian, build_guardian, wire_guardian, protocol_config,
#           protocol_values, PROFILES_SERVED, MAX_REQUEST_BYTES
# db_role: sqlite_wal_append_only (through ChainStore)

"""HERA's Guardian as deployed (F16): every part wired once, so the process
entry point (`__main__`), the tests and the live acceptance build the same
object.

The protocol configuration is HERA's, not a caller's choice:
- `policy_requires_provenance: true` (ACS-Provenance applicable): a client
  declaring `provenance_producer: none` is refused (C-05, -32002);
- `methods_evaluated` = the bundle's HERA_METHODS (every hook HERA emits);
- the profiles served, and required of a client: acs-core, acs-trace,
  acs-inspect, acs-inspect-dynamic, acs-provenance, acs-audit (the user's
  F16 brief; acs-crypto is excluded from the MVP and is never accepted);
- AgBOM serialisations `canonical` and `cyclonedx-1.6`; OCSF trace on.
Deployment values (port, store, keyring, trace sink, the per-request
timeout the ServerHello announces, the bundle's lists) come from
DeploymentConfig.

At build time the store terminates every session a previous Guardian left
open (AD-4: a restart ends live sessions).

`wire_guardian` is the wiring both modes share (D-3b): the restart sweep, the
policy engine, the core and the callbacks that pin a session's key and end it
in the core. `build_guardian` gives it the file keyring, the store and the
trace sink; the browser mode (guardian/browser) gives it a keyring held in
memory and NullTrace, so the two can't drift."""

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from guardian.acs_guardian.binding import SessionKeyBinding
from guardian.acs_guardian.bundle import HERA_METHODS, BundleConfig
from guardian.acs_guardian.config import DEFAULT_MAX_SESSIONS, GuardianConfig
from guardian.acs_guardian.core import GuardianCore
from guardian.acs_guardian.engine import PolicyEngine
from guardian.acs_guardian.store import TENANT_ID, ChainStore
from guardian.acs_guardian.trace import NullTrace, TraceSink
from guardian.shared.acs.identifiers import format_timestamp
from guardian.shared.acs.keyring import FORBIDDEN_DIRS, Keyring, inside_forbidden

PROFILES_SERVED = frozenset({"acs-core", "acs-trace", "acs-inspect", "acs-inspect-dynamic",
                             "acs-provenance", "acs-audit"})
LOOPBACK = "127.0.0.1"
ENDPOINT_PATH = "/acs/v0.1"
MAX_REQUEST_BYTES = 1 << 20


@dataclass(frozen=True)
class DeploymentConfig:
    store_dir: Path
    keyring_path: Path
    trace_path: Optional[Path]
    timeout_default_ms: int
    port: int = 8095
    host: str = LOOPBACK
    bundle: BundleConfig = field(default_factory=BundleConfig)
    max_request_bytes: int = MAX_REQUEST_BYTES
    requests_per_second: int = 500
    max_sessions: int = DEFAULT_MAX_SESSIONS
    keyring_group: Optional[str] = None  # Q10: query_api's user reads the keyring through it
    tenant_id_pattern: re.Pattern = TENANT_ID  # D-1b: store.py's fixed check still applies
    forbidden_dirs: tuple = FORBIDDEN_DIRS  # D-1b: added to the repository, never instead

    def __post_init__(self):
        if self.host != LOOPBACK:  # AD-2 constraint 1: no other bind, no fallback
            raise ValueError("the Guardian listens on 127.0.0.1 only")
        if self.trace_path is not None:  # R-20, R-23; TraceSink checks again at each write
            if not Path(self.trace_path).is_absolute():
                raise ValueError("the trace file path must be absolute")
            if inside_forbidden(Path(self.trace_path).resolve(), self.forbidden_dirs):
                raise ValueError("the trace file must live outside the repository")
        if type(self.port) is not int or not 0 <= self.port <= 65535:  # 0: an ephemeral port
            raise ValueError("port must be an int from 0 to 65535")
        for name in ("timeout_default_ms", "max_request_bytes", "requests_per_second",
                     "max_sessions"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive int")


@dataclass
class Guardian:
    core: GuardianCore
    engine: PolicyEngine
    store: ChainStore
    keyring: Keyring
    binding: SessionKeyBinding
    trace: object
    terminated_at_start: int


def protocol_values(*, timeout_default_ms: int, max_request_bytes: int = MAX_REQUEST_BYTES,
                    max_sessions: int = DEFAULT_MAX_SESSIONS) -> GuardianConfig:
    return GuardianConfig(
        policy_requires_provenance=True, methods_evaluated=HERA_METHODS,
        timeout_default_ms=timeout_default_ms,
        max_request_bytes=max_request_bytes, max_sessions=max_sessions,
        profiles_accepted=PROFILES_SERVED, profiles_required=PROFILES_SERVED,
        agbom_serialisations=("canonical", "cyclonedx-1.6"), ocsf_trace=True)


def protocol_config(deployment: DeploymentConfig) -> GuardianConfig:
    return protocol_values(timeout_default_ms=deployment.timeout_default_ms,
                           max_request_bytes=deployment.max_request_bytes,
                           max_sessions=deployment.max_sessions)


def build_guardian(deployment: DeploymentConfig, *,
                   clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                   keyring: Optional[Keyring] = None) -> Guardian:
    keyring = keyring or Keyring(deployment.keyring_path, shared_group=deployment.keyring_group,
                                 forbidden_dirs=deployment.forbidden_dirs)
    keyring.active()  # refuses to start without a usable active key
    store = ChainStore(deployment.store_dir, tenant_id_pattern=deployment.tenant_id_pattern,
                       forbidden_dirs=deployment.forbidden_dirs)

    def make_trace():
        return (TraceSink(deployment.trace_path, forbidden_dirs=deployment.forbidden_dirs)
                if deployment.trace_path else NullTrace())
    return wire_guardian(protocol_config(deployment), deployment.bundle, store=store,
                         keyring=keyring, make_trace=make_trace, clock=clock,
                         capacity=deployment.max_sessions)


def wire_guardian(config: GuardianConfig, bundle: BundleConfig, *, store: ChainStore, keyring,
                  make_trace: Callable[[], object], clock: Callable[[], datetime],
                  capacity: int) -> Guardian:
    """`keyring` offers active_key_id() and resolve() (Keyring, or the browser's
    DemoKeyring). The trace is made after the restart sweep, as before D-3b, so a
    sweep that fails starts no trace thread."""
    terminated = store.terminate_open_sessions(format_timestamp(clock()))
    trace = make_trace()
    binding = SessionKeyBinding(keyring)
    engine = PolicyEngine(store, bundle, inspect=True, trace=trace, clock=clock,
                          capacity=capacity)
    core = GuardianCore(config, resolver=keyring.resolve, binding=binding,
                        hook_handler=engine.handle, clock=clock, lifecycle=engine)
    engine.on_established.append(binding.pin)
    engine.on_ended.extend([core.end_session, binding.unpin])
    return Guardian(core, engine, store, keyring, binding, trace, terminated)
