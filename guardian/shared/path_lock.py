# component: shared_mimo_hub
# role: path_lock_registry_key
# consumes: none
# produces: path_lock_key
# db_role: none

"""The key a per-file lock registry uses for a path (HERA-024-SUB-8 part 8C).

Several modules keep a process-wide dict of locks, one per file or folder, so
that every writer of that file shares one lock. The key must be the same for
every spelling of the same path, and it must not depend on the filesystem.

Path.resolve() failed the second rule: on Windows it sometimes returned the
extended-length form (\\\\?\\C:\\...) while the file's folder was being created
by a concurrent first write, and sometimes the plain form. One file then had
two keys and two locks, and /query/stream lost trajectory steps.

os.path.abspath is a pure string operation (it makes the path absolute and
normalises "." and ".."), and os.path.normcase folds case on Windows. HERA
builds these paths itself, so symlinks don't need resolving.
"""

import os
from pathlib import Path
from typing import Union


def path_lock_key(path: Union[str, "os.PathLike[str]", Path]) -> str:
    """The registry key for path: absolute, normalised and case-folded where
    the filesystem is case-insensitive, without touching the filesystem."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))
