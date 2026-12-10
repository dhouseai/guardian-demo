# component: acs_guardian
# role: acs_guardian_session_key_binding
# consumes: guardian/shared/acs/keyring.py
# produces: SessionKeyBinding
# db_role: none

"""The real session-to-key binding T03 asked for (F16-T12; T02 spec §7;
the user's F16 brief on the key lifecycle).

GuardianCore calls the binding before it accepts a VERIFIED signature:
- for an established session, the key_id pinned when it started: a
  request signed with any other key, even a valid one, is
  `sig.key_not_bound` (-32004);
- for a session not established yet (a ClientHello), the keyring's active
  key: a new session can only start under the active key, never a retired
  or revoked one.
The engine pins at `established` and unpins when the session ends. A
revoked pinned key still binds, but the keyring no longer resolves it, so
every later request of that session fails verification (-32004): revocation
invalidates the sessions using the key. A keyring that can't be read makes
the binding raise, which is `internal.key_binding_failed` (-32603)."""

import threading

from guardian.shared.acs.keyring import Keyring


class SessionKeyBinding:
    def __init__(self, keyring: Keyring):
        self._keyring = keyring
        self._pins: dict[str, str] = {}
        self._lock = threading.Lock()

    def __call__(self, session_id: str) -> str:
        with self._lock:
            pinned = self._pins.get(session_id)
        return pinned if pinned is not None else self._keyring.active_key_id()

    def pin(self, session_id: str, key_id: str) -> None:
        with self._lock:
            self._pins[session_id] = key_id

    def unpin(self, session_id: str) -> None:
        with self._lock:
            self._pins.pop(session_id, None)

    def pinned(self, session_id: str):
        with self._lock:
            return self._pins.get(session_id)
