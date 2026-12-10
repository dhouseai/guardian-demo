# component: shared_mimo_hub
# role: model_host_session_client
# consumes: the model host's /sessions routes (its server half, not in this repository)
# produces: HostSession, host_call, role_model
# db_role: none

"""A session on the model host, from another service (HERA-024-SUB-6 R7,
close-out B1): a caller holds one on a host-served model for a whole
shared call. role_model() reads the host's resolution
of a role (Phase 3 S8, role_wire).

    with HostSession(host_url, "qwen3-14b@q4_k_s", token) as session:
        ...  # the teacher stays loaded and in use until the block ends

Opening it is the refusal point, before any work starts:
- 409 (a fit check holds the GPU) raises FitCheckInProgress;
- any other refusal (503 no room, 404 not served, 502 failed to load, 5xx,
  or the host unreachable) raises VramLockBusy with the host's message.

A background thread renews it every lease_s / 3, timed from the start of each
attempt, so one failed renewal (refused, or hung until its one-beat timeout)
is retried while the lease still has a beat left. If a renewal finds the
session gone (it lapsed, or reached the 15-minute maximum hold), the block
still finishes (R4: finish and flag): lost is set and it's logged at error
level. Closing is best effort; a session that isn't closed lapses on its own.
"""

import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

from guardian.shared.model_host.config import HostedModel
from guardian.shared.model_host.errors import FitCheckInProgress, WeightsNotVerified
from guardian.shared.model_host.provenance import ProvenanceUnavailable
from guardian.shared.model_host.role_wire import (
    ROLES_PATH,
    hosted_model_from_dict,
    raise_governance_error,
)
from guardian.shared.vram_scheduler import VramLockBusy

logger = logging.getLogger(__name__)

TIMEOUT_S = 30.0  # opening may include loading the model; the host answers after the load
OPEN_TIMEOUT_S = 330.0  # llama-server's readiness wait (300 s) plus a margin
# A role's resolution only reads the host's configuration, and the evolution
# API asks for it again while it holds the GPU lock: a hung host must not
# hold that lock for long.
ROLE_TIMEOUT_S = 5.0


def host_call(
    base_url: str,
    method: str,
    path: str,
    body=None,
    token: Optional[str] = None,
    timeout: float = TIMEOUT_S,
):
    """(status, JSON body) of one call to the model host; an error status
    is returned, not raised. OSError (URLError, timeouts) or ValueError (a
    body that isn't JSON) when there's no usable answer."""
    data = json.dumps(body if body is not None else {}).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=data if method == "POST" else None,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read() or b"{}")
        except ValueError:
            payload = {}
        finally:
            exc.close()
        return exc.code, payload


def role_model(
    base_url: str, role: str, token: Optional[str] = None, timeout: float = ROLE_TIMEOUT_S
) -> HostedModel:
    """The HostedModel the host resolves role to (GET /roles/<role>, S8),
    rebuilt from every field the host sent. RoleNotResolvable as the host
    refused it. VramLockBusy only when the host is unavailable for now:
    unreachable, timed out (ROLE_TIMEOUT_S: resolving reads configuration,
    so a host that hasn't answered by then is treated as down), the
    connection broken mid-answer, a 503, or another typed refusal (resolving
    loads nothing, so a weights or provenance refusal isn't the role's).
    RuntimeError for what retrying won't change: an invalid base_url, any
    other status (a wrong token's 401, a host without the route's 404, ...)
    or an answer that isn't JSON or a hosted model."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        # e.g. "localhost:8090", which urllib would refuse as a URLError (an OSError)
        raise RuntimeError(f"the model host URL {base_url!r} is invalid: not an http(s) URL")
    path = ROLES_PATH + urllib.parse.quote(role, safe="")
    try:
        status, body = host_call(base_url, "GET", path, token=token, timeout=timeout)
    except http.client.InvalidURL as exc:  # an HTTPException, but configuration
        raise RuntimeError(f"the model host URL {base_url!r} is invalid: {exc}") from exc
    except (OSError, http.client.HTTPException) as exc:  # URLError, timeouts, IncompleteRead
        raise VramLockBusy(f"the model host is unreachable: {exc}") from exc
    except ValueError as exc:
        if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
            raise RuntimeError(f"the model host's answer for role {role!r} isn't JSON") from exc
        raise RuntimeError(f"the model host URL {base_url!r} is invalid: {exc}") from exc
    error = body.get("error") if isinstance(body, dict) else None
    if status != 200:
        try:
            raise_governance_error(error)
        except (WeightsNotVerified, ProvenanceUnavailable) as exc:
            raise VramLockBusy(f"the model host can't serve role {role!r}: {exc}") from exc
        message = error.get("message", "") if isinstance(error, dict) else ""
        refusal = f"the model host answered {status} for role {role!r}: {message}"
        raise VramLockBusy(refusal) if status == 503 else RuntimeError(refusal)
    try:
        return hosted_model_from_dict(body.get("model"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"the model host's answer for role {role!r} is invalid: {exc}") from exc


class HostSession:
    def __init__(self, base_url: str, model_key: str, token: Optional[str] = None):
        self._base_url = base_url.rstrip("/")
        self.model_key = model_key
        self._token = token
        self.session_id: Optional[str] = None
        self.lost = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _call(self, method: str, path: str, body=None, timeout: float = TIMEOUT_S):
        return host_call(self._base_url, method, path, body, self._token, timeout)

    def open(self) -> "HostSession":
        try:
            status, body = self._call(
                "POST", "/sessions", {"model": self.model_key}, timeout=OPEN_TIMEOUT_S
            )
        except (OSError, ValueError) as exc:  # URLError, timeouts, a bad answer
            raise VramLockBusy(f"the model host is unreachable: {exc}") from exc
        message = (body.get("error") or {}).get("message", "") if isinstance(body, dict) else ""
        if status == 409:
            raise FitCheckInProgress(f"model host: {message or 'a fit check holds the GPU'}")
        if status != 201 or not isinstance(body.get("session_id"), str):
            raise VramLockBusy(
                f"model host refused a session on {self.model_key}: {status} {message}"
            )
        self.session_id = body["session_id"]
        interval = float(body.get("lease_s", 30)) / 3
        self._thread = threading.Thread(target=self._renew_loop, args=(interval,), daemon=True)
        self._thread.start()
        return self

    def _renew_loop(self, interval_s: float) -> None:
        # Beats are timed from each attempt's start: waiting a full beat after
        # a renewal that timed out put the next one at the lease's end
        # (HERA-024 container validation, D2), so the session lapsed.
        next_beat = time.monotonic() + interval_s
        while not self._stop.wait(max(0.0, next_beat - time.monotonic())):
            next_beat = time.monotonic() + interval_s
            try:
                # At most one beat: a renewal that hangs for the whole lease
                # would let the session lapse before the next one is tried.
                status, _ = self._call(
                    "POST", f"/sessions/{self.session_id}/renew", timeout=interval_s
                )
            except (OSError, ValueError) as exc:
                logger.warning("renewing host session %s failed: %s", self.session_id, exc)
                continue  # retried at the next beat, a beat before the lease ends
            if status in (401, 403, 404):  # gone, or it can never be renewed again
                self.lost = True
                logger.error(
                    "host session %s on %s was lost (%s: lapsed, at its maximum hold, or "
                    "the token was refused); finishing the work anyway (R4)",
                    self.session_id,
                    self.model_key,
                    status,
                )
                return
            if status != 200:  # retried at the next beat; a lapse shows up as 404
                logger.warning("renewing host session %s: %s", self.session_id, status)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=TIMEOUT_S)
        if self.session_id is None or self.lost:
            return
        try:
            self._call("DELETE", f"/sessions/{self.session_id}")
        except (OSError, ValueError) as exc:
            logger.warning(
                "closing host session %s failed (it will lapse): %s", self.session_id, exc
            )

    def __enter__(self) -> "HostSession":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
