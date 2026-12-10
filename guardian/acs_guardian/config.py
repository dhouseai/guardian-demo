# component: acs_guardian
# role: acs_guardian_configuration
# consumes: none
# produces: GuardianConfig, DEFAULT_SKEW_WINDOW_MS, MAX_SKEW_WINDOW_MS, DEFAULT_MAX_SESSIONS
# db_role: none

"""The Guardian's protocol configuration (F16-T03).

Fields with no default are decisions this task doesn't make, so a caller must
state them: whether policy requires provenance (C-05; the Provenance profile
is undecided), which methods the Guardian evaluates (C-02; the decision
engine is T05's) and the default timeout (C-02; the latency budget is
T06/T07's). Pinned or decided values have defaults: the skew window
(spec.md:317, 300,000 ms) and the transport (AD-2, `http`).

HERA limits, not pinned requirements (decomposition §I.19):
- `skew_window_ms` at most 86,400,000 ms (24 hours), a proposed policy limit
  (review finding 6). The pinned schema sets only `minimum: 0`. A window
  wider than a day no longer bounds freshness in any useful sense, and a
  value past `timedelta`'s range would make every skew check fail.
- `max_request_bytes`: the T02 parser's byte cap (T02 spec OI-8: the value
  is T03's).
- `max_requests_per_session` bounds one session's replay state: past it the
  Guardian refuses with -32603 rather than forget a request_id, because a
  duplicate must be rejected for the whole session (spec.md:317).
- `max_sessions` bounds the session table (review finding 3): past it a new
  handshake is refused with -32000. Sessions are never evicted or expired
  here; their lifecycle (sessionEnd, persistence) is T04's. The default 100
  bounds replay state at about 1.2 GB in the worst case (100 sessions x
  100,000 request_ids x about 119 bytes each, measured with tracemalloc)."""

from dataclasses import dataclass

DEFAULT_SKEW_WINDOW_MS = 300_000
MAX_SKEW_WINDOW_MS = 86_400_000
DEFAULT_MAX_SESSIONS = 100
TRANSPORTS = frozenset({"http", "https", "stdio"})
PROFILES = frozenset({"acs-core", "acs-trace", "acs-inspect", "acs-inspect-dynamic",
                      "acs-provenance", "acs-crypto", "acs-audit"})
SERIALISATIONS = frozenset({"canonical", "cyclonedx-1.6", "spdx-3.0", "swid"})


def _positive_int(value) -> bool:
    return type(value) is int and value > 0


@dataclass(frozen=True)
class GuardianConfig:
    policy_requires_provenance: bool
    methods_evaluated: frozenset
    timeout_default_ms: int
    selected_transport: str = "http"
    skew_window_ms: int = DEFAULT_SKEW_WINDOW_MS
    max_request_bytes: int = 1 << 20
    max_requests_per_session: int = 100_000
    max_sessions: int = DEFAULT_MAX_SESSIONS
    # F16 profiles (the user's brief): what the ServerHello accepts and what a
    # client must declare to be served; the AgBOM serialisations offered; OCSF
    # trace emission. Empty defaults keep the T03 ServerHello unchanged.
    profiles_accepted: frozenset = frozenset()
    profiles_required: frozenset = frozenset()
    agbom_serialisations: tuple = ()
    ocsf_trace: bool = False

    def __post_init__(self):
        for name in ("profiles_accepted", "profiles_required"):
            value = getattr(self, name)
            if type(value) is not frozenset or not value <= PROFILES:
                raise ValueError(f"{name} must be a frozenset of pinned profile names")
        if not self.profiles_required <= self.profiles_accepted | {"acs-core"}:
            raise ValueError("a required profile must also be accepted")
        if type(self.agbom_serialisations) is not tuple or not set(
                self.agbom_serialisations) <= SERIALISATIONS:
            raise ValueError("agbom_serialisations must be a tuple of pinned formats")
        if type(self.ocsf_trace) is not bool:
            raise ValueError("ocsf_trace must be a bool")
        if type(self.policy_requires_provenance) is not bool:
            raise ValueError("policy_requires_provenance must be a bool")
        if type(self.methods_evaluated) is not frozenset or not all(
                type(method) is str and method for method in self.methods_evaluated):
            raise ValueError("methods_evaluated must be a frozenset of method names")
        if self.selected_transport not in TRANSPORTS:
            raise ValueError("selected_transport must be http, https or stdio")
        if type(self.skew_window_ms) is not int or not \
                0 <= self.skew_window_ms <= MAX_SKEW_WINDOW_MS:
            raise ValueError("skew_window_ms must be an int from 0 to 86,400,000")
        for name in ("timeout_default_ms", "max_request_bytes", "max_requests_per_session",
                     "max_sessions"):
            if not _positive_int(getattr(self, name)):
                raise ValueError(f"{name} must be a positive int")
