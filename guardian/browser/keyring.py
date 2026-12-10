# component: browser
# role: browser_demo_keyring
# consumes: guardian/shared/acs/keyring.py (parse_keyring)
# produces: DemoKeyring
# db_role: none

"""The browser mode's keyring (D-3b): a keyring document held in memory.

It skips Keyring's file checks (an absolute path outside the repository, the
owner and mode bits) because there is no file: the document is generated
for one page load or run, or passed in as bytes, and never written anywhere.
Server mode never uses this class; `build_guardian` reads the keyring file.

The rules that don't depend on a file are Keyring's, through the same
`parse_keyring`: the format, exactly one active key named by
`active_key_id`, key_ids of the form hk-<16 hex>, every IKM at least 32
bytes. A `revoked` or unknown key_id resolves to KeyError; a `retired` one
still resolves, so sessions already pinned to it keep verifying. The
document can't change after it is read, so Keyring's re-read and IKM
fingerprint pinning have nothing to guard here."""

import base64
import json
import secrets
from datetime import datetime, timezone

from guardian.shared.acs.identifiers import format_timestamp
from guardian.shared.acs.keyring import FORMAT, MIN_IKM_BYTES, parse_keyring


class DemoKeyring:
    def __init__(self, data: bytes):
        """`data` is a guardian-keyring-v1 document; KeyringError if it breaks a rule."""
        self._snapshot = parse_keyring(data)

    @classmethod
    def generate(cls) -> "DemoKeyring":
        """One fresh active key from the CSPRNG (a browser's crypto.getRandomValues
        under Pyodide)."""
        key_id = f"hk-{secrets.token_hex(8)}"
        ikm = base64.b64encode(secrets.token_bytes(MIN_IKM_BYTES)).decode("ascii")
        document = {"format": FORMAT, "active_key_id": key_id, "keys": [
            {"key_id": key_id, "status": "active", "ikm": ikm,
             "created": format_timestamp(datetime.now(timezone.utc))}]}
        return cls(json.dumps(document).encode("utf-8"))

    def active(self) -> tuple[str, bytes]:
        """The key_id and IKM a new session must use."""
        entry = self._snapshot.entries[self._snapshot.active_key_id]
        return entry.key_id, entry.ikm

    def active_key_id(self) -> str:
        return self._snapshot.active_key_id

    def resolve(self, key_id: str) -> bytes:
        """The IKM for key_id; KeyError for an unknown or revoked key_id."""
        entry = self._snapshot.entries.get(key_id)
        if entry is None or entry.status == "revoked":
            raise KeyError(key_id)
        return entry.ikm
