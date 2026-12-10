# component: shared_acs
# role: acs_keyring_provisioning_cli
# consumes: guardian/shared/acs/keyring.py
# produces: init_keyring, rotate_keyring, revoke_key, key_status, main
# db_role: file_write_atomic

"""Provisioning for the ACS keyring (P4-SEC F16-T12; AD-3). The only writer
of the file keyring.py reads:

    python -m guardian.shared.acs.keygen init   PATH   # one active key; refuses an existing file
    python -m guardian.shared.acs.keygen rotate PATH   # a new active key; the old one retired
    python -m guardian.shared.acs.keygen revoke PATH KEY_ID
    python -m guardian.shared.acs.keygen status PATH   # key_ids and statuses, never key material
        [--forbidden-dir DIR ...]   # every command: PATH must be outside these and the repo

IKM comes from `secrets.token_bytes(32)` (the OS CSPRNG) and key_ids from
`secrets.token_hex(8)`. The file is written to a temporary file created
with mode 0600 in the same directory, synced, then atomically replaced, so
a reader sees the old keyring or the new one and nothing in between. No
default key exists: nothing works until `init` has run. Revoking the active
key is refused (rotate first), so a keyring always has an active key.

**Shared** (Q10: the Guardian runs as its own user, guardian-acs, and query_api
reads the keyring through a group): `init --group-read` makes it 0640 in
its directory's group, and rotate and revoke keep an existing keyring's
group read and group, so a rotation never locks query_api out. Never
group-writable, never open to others (keyring.py)."""

import argparse
import base64
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

from guardian.shared.acs.keyring import FORMAT, KeyringError, inside_forbidden, parse_keyring

IKM_BYTES = 32


def _new_key(status: str) -> dict:
    return {"key_id": f"hk-{secrets.token_hex(8)}", "status": status,
            "ikm": base64.b64encode(secrets.token_bytes(IKM_BYTES)).decode("ascii"),
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _shared_group(path: Path, group_read: bool):
    """The group a new keyring file is shared with (Q10), or None for 0600:
    the existing file's, if it is group-readable; with group_read, the
    directory's (a new shared keyring)."""
    if os.name != "posix":
        return None
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return os.stat(path.parent).st_gid if group_read else None
    return info.st_gid if info.st_mode & 0o040 else None


def _share(descriptor: int, gid: int) -> None:
    os.fchown(descriptor, -1, gid)
    os.fchmod(descriptor, 0o640)


def _write(path: Path, document: dict, group_read: bool = False) -> None:
    parse_keyring(json.dumps(document).encode("utf-8"))  # never write an unusable keyring
    gid = _shared_group(path, group_read)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        if gid is not None:
            _share(descriptor, gid)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(document, handle, indent=1, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _read(path: Path) -> dict:
    data = path.read_bytes()
    parse_keyring(data)
    return json.loads(data.decode("utf-8"))


def init_keyring(path: Path, group_read: bool = False) -> str:
    if path.exists():
        raise KeyringError("the keyring already exists: rotate it instead")
    key = _new_key("active")
    document = {"format": FORMAT, "active_key_id": key["key_id"], "keys": [key]}
    _write(path, document, group_read)
    return key["key_id"]


def rotate_keyring(path: Path) -> str:
    document = _read(path)
    for key in document["keys"]:
        if key["status"] == "active":
            key["status"] = "retired"
    key = _new_key("active")
    document["keys"].append(key)
    document["active_key_id"] = key["key_id"]
    _write(path, document)
    return key["key_id"]


def revoke_key(path: Path, key_id: str) -> None:
    document = _read(path)
    if key_id == document["active_key_id"]:
        raise KeyringError("the active key can't be revoked: rotate first")
    matches = [key for key in document["keys"] if key["key_id"] == key_id]
    if not matches:
        raise KeyringError("no such key_id")
    matches[0]["status"] = "revoked"
    _write(path, document)


def key_status(path: Path) -> list:
    document = _read(path)
    return [(key["key_id"], key["status"]) for key in document["keys"]]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m guardian.shared.acs.keygen")
    parser.add_argument("command", choices=("init", "rotate", "revoke", "status"))
    parser.add_argument("path", type=Path)
    parser.add_argument("key_id", nargs="?")
    parser.add_argument("--group-read", action="store_true",
                        help="init only: 0640, shared with the directory's group (Q10)")
    parser.add_argument("--forbidden-dir", type=Path, action="append", default=[],
                        help="a directory the keyring must not be in, besides the repository")
    args = parser.parse_args(argv)
    path = args.path.resolve()
    if args.group_read and args.command != "init":
        parser.error("--group-read applies to init only (rotate and revoke keep the mode)")
    try:
        if inside_forbidden(path, tuple(p.resolve() for p in args.forbidden_dir)):
            raise KeyringError("the keyring must live outside the repository")
        if args.command == "init":
            print(init_keyring(path, args.group_read))
        elif args.command == "rotate":
            print(rotate_keyring(path))
        elif args.command == "revoke":
            if not args.key_id:
                parser.error("revoke needs a KEY_ID")
            revoke_key(path, args.key_id)
        else:
            for key_id, status in key_status(path):
                print(key_id, status)
    except (KeyringError, OSError) as exc:
        print(f"keygen: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
