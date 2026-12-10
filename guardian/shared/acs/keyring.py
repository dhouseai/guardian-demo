# component: shared_acs
# role: acs_pre_shared_key_provider
# consumes: a keyring file outside the repository (AD-3)
# produces: Keyring, KeyringError, parse_keyring, REPO_ROOT (the default forbidden
#           directory), FORBIDDEN_DIRS, inside_forbidden
# db_role: file_read_only

"""The ACS HMAC input keying material (IKM) provider (P4-SEC F16-T12; AD-3,
decomposition §I.11). Both the Guardian and HERA's client read the same
keyring file; T02 derives each session's key from the IKM (kdf.py).

**The file** is UTF-8 JSON, outside the repository checkout:
    {"format": "guardian-keyring-v1", "active_key_id": "hk-<16 hex>",
     "keys": [{"key_id": "hk-<16 hex>", "status": "active"|"retired"|"revoked",
               "ikm": "<standard Base64 of at least 32 CSPRNG bytes>",
               "created": "<RFC 3339>"}]}
`keygen.py` writes it (secrets.token_bytes, mode 0600, atomic replace). The
CSPRNG origin can't be checked from the bytes; the length can.

**Rules** (each failure is KeyringError, a configuration fault: -32603 on
the Guardian, a refused turn on the client; never a stale or default key):
- the path is absolute and outside the repository (AD-3; F17 off the path)
  and outside every other directory in `forbidden_dirs` (D-1b). The
  setting adds directories; REPO_ROOT, the default, is always checked;
- on POSIX the file is owned by this process's user and has no group or
  other permission bits (AD-3 "restrictive permissions"); Windows has no
  such check here, and the live placement is WSL2 (R-1);
- **shared** (Q10: the Guardian as its own OS user, guardian-acs): with
  shared_group, the file may also be readable, never writable, by that one
  group (mode 0640 at most: the Guardian's user and query_api's are its
  members), and must have it as its group; with owner, it must be owned by
  that user instead of this process's (query_api reads a keyring the
  Guardian's user owns). Other bits are refused as before;
- exactly one active key, named by `active_key_id`; unique key_ids of the
  opaque form `hk-` plus 16 lowercase hex digits (not secret);
- every IKM decodes strictly to at least 32 bytes.

**Lifecycle** (the user's F16 brief, settling Q9): a new session uses the
active key and is pinned to its key_id when it starts (the Guardian's
binding and the client's session both pin it). Rotation makes a new key
active and the old one `retired`: a retired key still verifies the sessions
already pinned to it and starts none. A `revoked` (or removed) key resolves
for nothing (KeyError), so sessions pinned to it fail every later step (T02:
-32004 on the Guardian, a denial on the client) and no new session uses it.
The generation is pinned too: this process remembers each key_id's IKM
fingerprint, and a key_id whose IKM later changes is refused for good (a
re-keyed id is not the same key).

The file is re-read when its stat signature changes (rotation and
revocation need no restart), and a read counts only if a stat taken after
it agrees (the F03 TokenFileCache rule). IKM is never logged or repr'd."""

import base64
import binascii
import hashlib
import json
import logging
import os
import re
import stat
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

logger = logging.getLogger(__name__)
FORMAT = "guardian-keyring-v1"
MIN_IKM_BYTES = 32
KEY_ID = re.compile(r"hk-[0-9a-f]{16}", re.ASCII)
STATUSES = frozenset({"active", "retired", "revoked"})
REPO_ROOT = Path(__file__).resolve().parents[3]
FORBIDDEN_DIRS = (REPO_ROOT,)


class KeyringError(Exception):
    """The keyring can't be used. The message names the rule, never a key."""


@dataclass(frozen=True)
class KeyEntry:
    key_id: str
    status: str
    fingerprint: str
    ikm: bytes = field(repr=False)


@dataclass(frozen=True)
class KeyringSnapshot:
    active_key_id: str
    entries: Mapping[str, KeyEntry]


def _decode_ikm(text) -> bytes:
    if type(text) is not str or not text.isascii():
        raise KeyringError("an ikm is not ASCII Base64 text")
    try:
        ikm = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise KeyringError("an ikm is not standard Base64") from None
    if len(ikm) < MIN_IKM_BYTES:
        raise KeyringError("an ikm is shorter than 32 bytes")
    return ikm


def parse_keyring(data: bytes) -> KeyringSnapshot:
    try:
        document = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise KeyringError("the keyring is not UTF-8 JSON") from None
    if type(document) is not dict or document.get("format") != FORMAT:
        raise KeyringError("the keyring format is not guardian-keyring-v1")
    keys = document.get("keys")
    if type(keys) is not list or not keys:
        raise KeyringError("the keyring has no keys")
    entries: dict[str, KeyEntry] = {}
    for item in keys:
        if type(item) is not dict:
            raise KeyringError("a key entry is not an object")
        key_id, status = item.get("key_id"), item.get("status")
        if type(key_id) is not str or not KEY_ID.fullmatch(key_id):
            raise KeyringError("a key_id is not of the form hk-<16 hex>")
        if key_id in entries:
            raise KeyringError("a key_id appears twice")
        if status not in STATUSES:
            raise KeyringError("a key status is not active, retired or revoked")
        ikm = _decode_ikm(item.get("ikm"))
        entries[key_id] = KeyEntry(key_id, status, hashlib.sha256(ikm).hexdigest(), ikm)
    active = document.get("active_key_id")
    actives = [entry.key_id for entry in entries.values() if entry.status == "active"]
    if actives != [active]:
        raise KeyringError("exactly one key must be active, and it must be active_key_id")
    return KeyringSnapshot(active, entries)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def inside_forbidden(path: Path, forbidden_dirs) -> bool:
    """Whether the resolved `path` is inside REPO_ROOT or any of
    `forbidden_dirs`: a setting can add directories, never drop the
    repository, so this is not a way to turn the check off."""
    if type(forbidden_dirs) is not tuple:
        raise TypeError("forbidden_dirs must be a tuple of paths")
    return any(_inside(path, Path(root).resolve()) for root in (REPO_ROOT, *forbidden_dirs))


def _uid_of(name: str) -> int:
    import pwd

    return pwd.getpwnam(name).pw_uid


def _gid_of(name: str) -> int:
    import grp

    return grp.getgrnam(name).gr_gid


class Keyring:
    def __init__(self, path, *, forbidden_dirs: tuple = FORBIDDEN_DIRS,
                 check_permissions: Optional[bool] = None,
                 shared_group: Optional[str] = None, owner: Optional[str] = None):
        candidate = Path(path)
        if not candidate.is_absolute():
            raise KeyringError("the keyring path must be absolute")
        resolved = candidate.resolve()
        if inside_forbidden(resolved, forbidden_dirs):
            raise KeyringError("the keyring must live outside the repository")
        self._path = resolved
        self._check_permissions = os.name == "posix" if check_permissions is None \
            else check_permissions
        if owner is not None and shared_group is None:
            raise KeyringError("a keyring owned by another user must be shared through a group")
        self._shared_gid = self._owner_uid = None
        if self._check_permissions:
            try:
                if shared_group is not None:
                    self._shared_gid = _gid_of(shared_group)
                if owner is not None:
                    self._owner_uid = _uid_of(owner)
            except KeyError:
                raise KeyringError("the keyring's shared group or owner doesn't exist") from None
        self._lock = threading.Lock()
        self._signature = None
        self._snapshot: Optional[KeyringSnapshot] = None
        self._pins: dict[str, str] = {}
        self._compromised: set[str] = set()

    @property
    def path(self) -> Path:
        return self._path

    def _stat(self):
        try:
            info = os.stat(self._path)
        except OSError:
            raise KeyringError("the keyring file can't be read") from None
        if not stat.S_ISREG(info.st_mode):
            raise KeyringError("the keyring is not a regular file")
        if self._check_permissions:
            self._check_mode(info)
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

    def _check_mode(self, info) -> None:
        if self._shared_gid is None:
            if info.st_mode & 0o077:
                raise KeyringError("the keyring is readable or writable by group or others")
        else:
            if info.st_mode & 0o037:
                raise KeyringError("the keyring is writable by its group, or open to others")
            if info.st_gid != self._shared_gid:
                raise KeyringError("the keyring's group is not its shared group")
        expected = self._owner_uid
        if expected is None and hasattr(os, "geteuid"):
            expected = os.geteuid()
        if expected is not None and info.st_uid != expected:
            raise KeyringError("the keyring is not owned by its expected user")

    def snapshot(self) -> KeyringSnapshot:
        """The current keyring, re-read if the file changed; KeyringError otherwise."""
        with self._lock:
            before = self._stat()
            if before == self._signature and self._snapshot is not None:
                return self._snapshot
            self._snapshot = self._signature = None
            try:
                data = self._path.read_bytes()
            except OSError:
                raise KeyringError("the keyring file can't be read") from None
            parsed = parse_keyring(data)
            if self._stat() != before:
                raise KeyringError("the keyring changed while it was read")
            self._pin(parsed)
            self._snapshot, self._signature = parsed, before
            return parsed

    def _pin(self, parsed: KeyringSnapshot) -> None:
        for key_id, entry in parsed.entries.items():
            pinned = self._pins.setdefault(key_id, entry.fingerprint)
            if pinned != entry.fingerprint and key_id not in self._compromised:
                self._compromised.add(key_id)
                logger.error("ACS key %s changed its key material: refused for good", key_id)

    def active(self) -> tuple[str, bytes]:
        """The key_id and IKM a new session must use."""
        snapshot = self.snapshot()
        entry = snapshot.entries[snapshot.active_key_id]
        if entry.key_id in self._compromised:
            raise KeyringError("the active key's material changed: refused")
        return entry.key_id, entry.ikm

    def active_key_id(self) -> str:
        return self.active()[0]

    def resolve(self, key_id: str) -> bytes:
        """T02's KeyResolver: the IKM for key_id. KeyError for an unknown,
        revoked or re-keyed key_id; KeyringError if the keyring is unusable."""
        entry = self.snapshot().entries.get(key_id)
        if entry is None or entry.status == "revoked" or key_id in self._compromised:
            raise KeyError(key_id)
        return entry.ikm
