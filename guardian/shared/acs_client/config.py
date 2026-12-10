# component: shared_acs_client
# role: acs_client_configuration
# consumes: environment
# produces: ClientConfig, load_client_config, parse_guardian_url, AGENT_ID
# db_role: none

"""The client's out-of-band configuration (F16-T06; AD-2 constraint 1; the
user's brief: "refuse invalid or unexpected transport configuration at
startup; no silent fallback").

Environment (read when a guarded turn starts, and by `check_configuration`
at query_api startup):
- `GUARDIAN_ACS_GUARDIAN_URL`, exactly `http://127.0.0.1:<port>/acs/v0.1`: the
  scheme `http` (AD-2), the host the literal `127.0.0.1` (not `localhost`,
  not an IPv6 or other address), an explicit port, that path, nothing else
  (no user info, query or fragment);
- `GUARDIAN_ACS_KEYRING`: the keyring file (keyring.py checks it);
- `GUARDIAN_ACS_KEYRING_GROUP` and `GUARDIAN_ACS_KEYRING_OWNER`, both or neither
  (Q10): the Guardian runs as its own user, which owns the keyring, and
  query_api reads it through that one group (mode 0640 at most). Each a
  POSIX user or group name;
- `GUARDIAN_ACS_AUDIT_DIR`: an absolute directory for HERA's decision record;
- `GUARDIAN_ACS_TURN_BUDGET_MS`, `GUARDIAN_ACS_REQUEST_TIMEOUT_MS`: optional
  overrides of the frozen budget values below, positive integers.
Anything missing or malformed is GuardConfigError: no guarded turn starts,
so no protected step runs (startup posture `refuse`, C-06).

**Budget values** (the user's brief: measured, then frozen before live
acceptance). `DEFAULT_REQUEST_TIMEOUT_MS` caps any one Guardian round trip and
`DEFAULT_TURN_BUDGET_MS` the cumulative Guardian time of one turn; each
request gets only what the turn has left. Measured 2026-10-20 on the approved
placement (WSL2, the Guardian a host process on 127.0.0.1, SQLite WAL
synchronous=FULL; a measurement script not in this repository, 60 full worker-turn sequences,
1,206 round trips): per request p50 2.2 ms, p99 6.6 ms, max 20.9 ms; per turn
(20 round trips) p50 61 ms, max 147 ms. Frozen at 2,000 ms per request (the
Guardian's ServerHello `default_ms` too) and 5,000 ms per turn: margins of
about 95x and 34x over the worst observed, so a loaded host doesn't turn into
false denials, while a silent or slow Guardian adds at most that to a turn."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from guardian.shared.acs_client.errors import GuardConfigError

GUARDIAN_URL_ENV = "GUARDIAN_ACS_GUARDIAN_URL"
KEYRING_ENV = "GUARDIAN_ACS_KEYRING"
KEYRING_GROUP_ENV = "GUARDIAN_ACS_KEYRING_GROUP"
KEYRING_OWNER_ENV = "GUARDIAN_ACS_KEYRING_OWNER"
POSIX_NAME = re.compile(r"[a-z_][a-z0-9_-]{0,31}", re.ASCII)
AUDIT_DIR_ENV = "GUARDIAN_ACS_AUDIT_DIR"
TURN_BUDGET_ENV = "GUARDIAN_ACS_TURN_BUDGET_MS"
REQUEST_TIMEOUT_ENV = "GUARDIAN_ACS_REQUEST_TIMEOUT_MS"
AGENT_ID = "hera-query-api"
PATH = "/acs/v0.1"
DEFAULT_TURN_BUDGET_MS = 5_000
DEFAULT_REQUEST_TIMEOUT_MS = 2_000


@dataclass(frozen=True)
class ClientConfig:
    port: int
    keyring_path: Path
    audit_dir: Path
    turn_budget_ms: int = DEFAULT_TURN_BUDGET_MS
    request_timeout_ms: int = DEFAULT_REQUEST_TIMEOUT_MS
    keyring_group: Optional[str] = None
    keyring_owner: Optional[str] = None


def parse_guardian_url(text: str) -> int:
    """The port of a valid Guardian URL; GuardConfigError otherwise."""
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise GuardConfigError("guardian_url_invalid") from None
    if parts.scheme != "http" or parts.netloc != f"127.0.0.1:{port}" or port is None \
            or not 1 <= port <= 65535 or parts.path != PATH or parts.query or parts.fragment:
        raise GuardConfigError("guardian_url_invalid")
    return port


def _positive(env, name: str, default: int) -> int:
    text = env.get(name)
    if text is None:
        return default
    if not text.isdigit() or int(text) <= 0:
        raise GuardConfigError(f"{name.lower()}_invalid")
    return int(text)


def load_client_config(env=None) -> ClientConfig:
    env = os.environ if env is None else env
    url = env.get(GUARDIAN_URL_ENV)
    if not url:
        raise GuardConfigError("guardian_url_missing")
    port = parse_guardian_url(url)
    keyring, audit = env.get(KEYRING_ENV), env.get(AUDIT_DIR_ENV)
    if not keyring or not Path(keyring).is_absolute():
        raise GuardConfigError("keyring_path_invalid")
    if not audit or not Path(audit).is_absolute():
        raise GuardConfigError("audit_dir_invalid")
    group, owner = env.get(KEYRING_GROUP_ENV), env.get(KEYRING_OWNER_ENV)
    if (group is None) != (owner is None):
        raise GuardConfigError("keyring_sharing_incomplete")
    if group is not None and not (POSIX_NAME.fullmatch(group) and POSIX_NAME.fullmatch(owner)):
        raise GuardConfigError("keyring_sharing_invalid")
    return ClientConfig(port=port, keyring_path=Path(keyring), audit_dir=Path(audit),
                        turn_budget_ms=_positive(env, TURN_BUDGET_ENV, DEFAULT_TURN_BUDGET_MS),
                        request_timeout_ms=_positive(env, REQUEST_TIMEOUT_ENV,
                                                     DEFAULT_REQUEST_TIMEOUT_MS),
                        keyring_group=group, keyring_owner=owner)
