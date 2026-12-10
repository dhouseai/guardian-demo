# component: playground
# role: playground_runtime_pins
# consumes: nothing (constants, and the bytes callers pass)
# produces: CORE_NAME, CORE_SHA256, CORE_URL, CDN, ROOTS, TEST_ROOTS, PYPI, BuildError,
#           sha256, pinned_hashes, closure, core_lock
# db_role: none

"""What the playground's site needs from outside the repository, in one place, so
`build.py` (which checks it) and `fetch_runtime.py` (which downloads it) can't
disagree (D-4d, R-68). Standard library only.

- The Pyodide 314.0.0 core archive, checked against the release's SHA-256.
- The Pyodide-built packages the Guardian needs: `ROOTS` closed over the lock's
  `depends`, each checked against its sha256 in that lock.
- `rfc8785` and `jsonschema` as the wheels `requirements-acs.txt` pins, by hash.
- For the test suite under Pyodide only (D-5a, R-72): `TEST_ROOTS`, fetched with
  `fetch_runtime.py --tests` and unpacked by `tools/pyodide/prepare.py`. `build.py`
  never reads it, so the site doesn't carry pytest."""

import hashlib
import io
import json
import tarfile

VERSION = "314.0.0"
CORE_NAME = f"pyodide-core-{VERSION}.tar.bz2"
CORE_SHA256 = "a4a568ca2ee0c8dcaaff00a714b42613a3298a7efb85b9e682a27bba0fce81f9"
CORE_URL = f"https://github.com/pyodide/pyodide/releases/download/{VERSION}/{CORE_NAME}"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
ROOTS = ("referencing", "rpds-py", "attrs", "jsonschema-specifications", "typing-extensions")
TEST_ROOTS = ("pytest",)
PYPI = (("rfc8785", "0.1.4"), ("jsonschema", "4.25.1"))


class BuildError(Exception):
    """The build or the fetch stopped; the message says which check failed."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned_hashes(reqs: str, name: str, version: str) -> set:
    """The sha256 hashes `requirements-acs.txt` pins for name==version."""
    found, inside = set(), False
    for line in reqs.splitlines():
        if line and not line[0].isspace():
            inside = line.lower().split()[0] == f"{name}=={version}"
        if inside and "--hash=sha256:" in line:
            found.add(line.split("--hash=sha256:")[1].split()[0])
    return found


def closure(lock: dict, roots) -> list:
    need, todo = [], list(roots)
    while todo:
        name = todo.pop()
        if name not in need:
            need.append(name)
            todo += lock[name]["depends"]
    return sorted(need)


def core_lock(core_data: bytes) -> dict:
    """The `packages` of the lock inside a core archive the caller has checked."""
    with tarfile.open(fileobj=io.BytesIO(core_data), mode="r:bz2") as tar:
        return json.loads(tar.extractfile("pyodide/pyodide-lock.json").read())["packages"]
