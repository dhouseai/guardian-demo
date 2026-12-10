# component: acs_guardian
# role: acs_guardian_chain_store_file_layout
# consumes: nothing (pathlib, os, winreg on Windows)
# produces: LAYOUT, LAYOUT_FILE, tenant_file_name, tenant_of, layout_problem,
#           existing_layout_problem, path_length_problem
# db_role: none (names files; store.py opens them)

"""How the chain store names its files (store.py's facade keeps the API).

**Names (R-17).** One SQLite file per tenant, `tenant_file_name(tenant_id)`:
`tenant-<the id's UTF-8 bytes in lowercase hex>.sqlite3`. Hex, not the id
itself, because NTFS, APFS and /mnt/c ignore case: `Acme` and `acme` must
never share a chain.

**Layout file (R-21).** A new store gets a `store-layout` file holding
`LAYOUT`. A directory with tenant files but no such file is from before
R-17: its names were the ids themselves, and one can also be valid hex for
another tenant (`tenant-3132` reads as tenant `12`). It is refused, never
migrated; so is a layout file with anything else in it. An empty one
counts as missing. The file is written to a temporary name, synced and
renamed, so another process or a crash never leaves a partial one.
`existing_layout_problem` is the same check for a store opened to read
only (note 7, D-3c): it writes nothing, and a missing file is refused.

**Path length (R-24).** The longest name is 151 characters with the
`-journal` suffix SQLite uses while it switches a new file to WAL. On
Windows with LongPathsEnabled off, a store directory with no room for it
under MAX_PATH is refused at start, not at a tenant's first session."""

import os
from pathlib import Path
from typing import Optional

LAYOUT_FILE = "store-layout"
LAYOUT = "tenant files: tenant-<UTF-8 hex>.sqlite3\n"
ON_WINDOWS = os.name == "nt"
_WINDOWS_MAX_PATH = 259  # MAX_PATH less the terminating NUL


def tenant_file_name(tenant_id: str) -> str:
    """The tenant's store file name: case-safe on any filesystem (R-17)."""
    return f"tenant-{tenant_id.encode('utf-8').hex()}.sqlite3"


def tenant_of(name: str) -> Optional[str]:
    """The tenant id a store file name encodes, or None."""
    digits = name[len("tenant-"):-len(".sqlite3")]
    try:
        tenant_id = bytes.fromhex(digits).decode("utf-8")
    except ValueError:
        return None
    return tenant_id if tenant_file_name(tenant_id) == name else None


LONGEST_NAME = len(tenant_file_name("x" * 64)) + len("-journal")  # 151


def long_paths_enabled() -> bool:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def path_length_problem(directory: Path) -> Optional[str]:
    """R-24: why this store directory can't hold the longest name, or None.
    Windows counts UTF-16 units, so a character outside the BMP counts 2."""
    room = _WINDOWS_MAX_PATH - 1 - LONGEST_NAME
    units = len(str(directory).encode("utf-16-le", "surrogatepass")) // 2
    if ON_WINDOWS and units > room and not long_paths_enabled():
        return (f"the store directory path is longer than {room} characters, too long for"
                " Windows' path limit; shorten it or turn on LongPathsEnabled")
    return None


_NEW = object()  # no layout file and no tenant files: a new store


def _found_problem(directory: Path):
    """None if the layout file is LAYOUT, _NEW, or why the store can't be used."""
    try:
        found = (directory / LAYOUT_FILE).read_text("utf-8")
    except FileNotFoundError:
        found = None
    except (OSError, UnicodeDecodeError):
        return f"{LAYOUT_FILE} in the store can't be read"
    if found == LAYOUT:
        return None
    if found:
        return f"{LAYOUT_FILE} in the store names a layout this Guardian doesn't know"
    if any(directory.glob("tenant-*.sqlite3")):
        return (f"the store has tenant files but no {LAYOUT_FILE} file: it was made"
                f" before {LAYOUT_FILE} files existed and isn't migrated; move it aside"
                " and start a new store directory")
    return _NEW


def layout_problem(directory: Path) -> Optional[str]:
    """R-21: why this store's layout can't be used, or None; a new store's
    layout file is written here."""
    problem = _found_problem(directory)
    if problem is _NEW:
        _write_marker(directory, directory / LAYOUT_FILE)
        return None
    return problem


def existing_layout_problem(directory: Path) -> Optional[str]:
    """Note 7: why this folder can't be read as a store, or None. Writes nothing."""
    problem = _found_problem(directory)
    if problem is _NEW:
        return f"the folder has no {LAYOUT_FILE} file, so it isn't a chain store"
    return problem


def _write_marker(directory: Path, marker: Path) -> None:
    temporary = directory / f".{LAYOUT_FILE}.{os.getpid()}.tmp"
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(LAYOUT)
        handle.flush()
        os.fsync(handle.fileno())
    if os.name == "posix":
        os.chmod(temporary, 0o600)
    os.replace(temporary, marker)
    if os.name == "posix":  # the rename itself survives a crash
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
