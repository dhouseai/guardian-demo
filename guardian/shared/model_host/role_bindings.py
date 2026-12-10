# component: shared_mimo_hub
# role: model_role_bindings
# consumes: guardian/shared/model_reservations.py
# produces: ROLE_WORKER, LIVE_ROLES, is_live_role, check_role, RoleNotResolvable,
#           ROLE_MODES, DEFAULT_ROLE_BINDINGS, check_bound_model, role_model_key,
#           parse_role_bindings
# db_role: none

"""The live model roles and the model bound to each (Phase 3 D-09, step S5).

D-09 makes worker the only live role: is_live_role() is the one membership
test, check_role() refuses any other role (provenance re-exports both, S7),
and adding a role needs a D-09 amendment.

A binding names the model key that fills a role:
- The host config's optional "roles" object, {"worker": "<model_key>"},
  checked when it loads (parse_role_bindings): it must bind every live role
  and only live roles, each to a configured model in the role's mode
  (ROLE_MODES). It replaces the default as a whole.
- Without one, DEFAULT_ROLE_BINDINGS: the worker is the measured worker row
  (model_reservations.WORKER_RESERVATION), the model search_tools used
  before S5.
- role_model_key(role) is the key a caller with no host configuration (HERA
  core, e.g. search_tools) asks for: the requested_key. The host's binding
  decides the served_key (in its server half).

This module is deliberately light: it imports no other model_host module,
so HERA core can read a binding without loading the host, and the host's
configuration (config.py) can import it without a cycle.
"""

from types import MappingProxyType
from typing import Iterable, Mapping

from guardian.shared.model_reservations import WORKER_RESERVATION

ROLE_WORKER = "worker"
LIVE_ROLES = frozenset({ROLE_WORKER})  # D-09: the MVP's only live model role
UNSUPPORTED_ROLE = "unsupported_role"  # not a live role (D-09)
BINDING_MISSING = "binding_missing"  # a live role no model is bound to
MODEL_MISSING = "model_missing"  # the bound key isn't a model this host serves
MODEL_INVALID = "model_invalid"  # the bound model can't fill the role as held
# The serving mode each live role calls its model in (the worker generates).
ROLE_MODES: Mapping[str, str] = MappingProxyType({ROLE_WORKER: "gen"})
DEFAULT_ROLE_BINDINGS: Mapping[str, str] = MappingProxyType(
    {ROLE_WORKER: WORKER_RESERVATION.model_key}
)
if set(ROLE_MODES) != LIVE_ROLES or set(DEFAULT_ROLE_BINDINGS) != LIVE_ROLES:
    raise ValueError("role_bindings: every live role (D-09) needs a mode and a default binding")


def is_live_role(role) -> bool:
    """Whether role is a live MVP model role (D-09)."""
    return isinstance(role, str) and role in LIVE_ROLES


class RoleNotResolvable(ValueError):
    """role can't be resolved to a model. reason is UNSUPPORTED_ROLE,
    BINDING_MISSING, MODEL_MISSING or MODEL_INVALID; the message names model
    keys only, never a path."""

    def __init__(self, role, reason: str, detail: str):
        self.role, self.reason, self.detail = role, reason, detail
        super().__init__(f"role {role!r} can't be resolved ({reason}): {detail}")


def check_role(role) -> None:
    """RoleNotResolvable (UNSUPPORTED_ROLE, a ValueError) unless role is a
    live MVP model role (D-09): one error for a bad role, from resolution and
    from provenance alike."""
    if not is_live_role(role):
        live = sorted(LIVE_ROLES)
        raise RoleNotResolvable(role, UNSUPPORTED_ROLE, f"the live roles are {live} (D-09)")


def check_bound_model(role: str, key, model) -> None:
    """The one rule for the model bound to a live role, applied at load
    (parse_role_bindings) and at resolution (by the model host's server half). model is
    what the configuration holds under key (None if nothing): RoleNotResolvable
    MODEL_MISSING without one, MODEL_INVALID unless it's under its own key and
    in the role's mode (ROLE_MODES)."""
    if model is None:
        raise RoleNotResolvable(role, MODEL_MISSING, f"its model {key!r} isn't served by this host")
    if getattr(model, "model_key", None) != key:
        raise RoleNotResolvable(role, MODEL_INVALID, f"{key!r} isn't a hosted model under that key")
    need = ROLE_MODES[role]
    if model.mode != need:
        raise RoleNotResolvable(role, MODEL_INVALID, f"{key!r} serves {model.mode!r}, not {need!r}")


def parse_role_bindings(raw, models: Iterable) -> Mapping[str, str]:
    """A host config's "roles" value, against its configured models (each
    with model_key and mode). None (absent): DEFAULT_ROLE_BINDINGS. Otherwise
    exactly what it binds: ValueError unless it's an object binding every
    live role and only live roles (D-09), each to a configured model in the
    role's mode."""
    if raw is None:
        return DEFAULT_ROLE_BINDINGS
    what = "model host config: roles"
    if not isinstance(raw, dict):
        raise ValueError(f"{what} must be an object, got {raw!r}")
    for role in raw:
        if not is_live_role(role):
            raise ValueError(f"{what}: {role!r} isn't a live role {sorted(LIVE_ROLES)} (D-09)")
    unbound = sorted(LIVE_ROLES - set(raw))
    if unbound:
        raise ValueError(f"{what} must bind every live role (D-09); {unbound} unbound")
    by_key = {model.model_key: model for model in models}
    for role, key in raw.items():
        try:
            check_bound_model(role, key, by_key.get(key) if isinstance(key, str) else None)
        except RoleNotResolvable as exc:
            raise ValueError(f"{what}: {exc}") from None
    return MappingProxyType(dict(raw))


def role_model_key(role: str, bindings: Mapping[str, str] = DEFAULT_ROLE_BINDINGS) -> str:
    """The model key bound to role in bindings: RoleNotResolvable if role
    isn't live (UNSUPPORTED_ROLE) or nothing is bound to it (BINDING_MISSING)."""
    check_role(role)
    key = bindings.get(role)
    if not isinstance(key, str) or not key:
        raise RoleNotResolvable(role, BINDING_MISSING, "no model is bound to it")
    return key
