# component: acs_guardian
# role: acs_guardian_policy_file
# consumes: a policy file outside the repository (Q10)
# produces: load_policy_file, policy_from_document, digest_set, PolicyFileError, FORMAT,
#           FORMAT_V2
# db_role: file_read_only

"""The Guardian's deployment policy as a file (Q10): the model lists the
command line otherwise carries (`--allowed-model`, `--banned-model`), kept
where query_api's user can read them but never change them.

    {"format": "guardian-policy-v1",
     "allowed_models": null | ["<64 lowercase hex>", ...],
     "banned_models": ["<64 lowercase hex>", ...]}

v2 (D-1b) is a whole policy: v1's three members, the policy's identity and
its tool map (bundle.py), each required:

    {"format": "guardian-policy-v2",
     "policy_id": "<ASCII>", "policy_version": "<ASCII>",
     "allowed_models": ..., "banned_models": ...,
     "tools": {"control_arguments": {"<tool>": ["<argument>", ...]},
               "ingestion_tool": {"steps/knowledgeRetrieval" | "steps/memoryContextRetrieval":
                                  "<tool>"},
               "model_tools": {"<tool>": "<AgBOM component id>"},
               "trusted_only_stores": ["<store>", ...]}}

Rules (each failure is PolicyFileError, so `serve` refuses to start, exit 2):
- the path is absolute, outside the repository and every other forbidden
  directory (keyring.inside_forbidden), and a regular file;
- on POSIX it is owned by root or by this process's user and is writable by
  neither its group nor others, and so is every folder above it, on the
  path as given and on the way to each symlink's target, since whoever can
  write one can swap the file in by rename (R-19, R-22). A sticky folder
  such as /tmp counts as writable. The file is then opened once, without
  following a link, and the open file is checked again (fstat);
- the document has exactly its format's members; each digest is 64 lowercase
  hex digits, none repeated. `allowed_models` null means no allowlist
  (BundleConfig's None); [] allows none. A v2 member BundleConfig refuses
  (an empty or non-ASCII policy name, a tool map under guardian-baseline) is a
  PolicyFileError too.
It is read once, at start: a change takes a Guardian restart.

`policy_from_document` (D-3b) applies the document rules alone, to a policy
given as data (the browser mode has no file); `load_policy_file` calls it
after its file checks, so both paths refuse the same documents."""

import json
import os
import re
import stat
from pathlib import Path

from guardian.acs_guardian.bundle import BundleConfig
from guardian.shared.acs.keyring import FORBIDDEN_DIRS, inside_forbidden

FORMAT = "guardian-policy-v1"
FORMAT_V2 = "guardian-policy-v2"
DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)
_OPEN = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
         | getattr(os, "O_BINARY", 0))
_MAX_LINKS = 40
MEMBERS = frozenset({"format", "allowed_models", "banned_models"})
MEMBERS_V2 = MEMBERS | {"policy_id", "policy_version", "tools"}
TOOL_MEMBERS = frozenset({"control_arguments", "ingestion_tool", "model_tools",
                          "trusted_only_stores"})


class PolicyFileError(ValueError):
    """The policy file can't be used. The message names the rule."""


def digest_set(value, name: str) -> frozenset:
    """The model digests a list names; PolicyFileError unless each is 64
    lowercase hex digits, none repeated. `serve --allowed-model` and
    `--banned-model` use it too, so a digest that could never match a model
    (upper case, padded) is refused rather than silently banning nothing."""
    if type(value) is not list or not all(
        type(item) is str and DIGEST.fullmatch(item) for item in value
    ):
        raise PolicyFileError(f"{name} must be a list of 64-digit lowercase hex digests")
    if len(set(value)) != len(value):
        raise PolicyFileError(f"{name} repeats a digest")
    return frozenset(value)


def _names(value, name: str) -> frozenset:
    if type(value) is not list or not all(type(item) is str and item for item in value):
        raise PolicyFileError(f"{name} must be a list of names")
    if len(set(value)) != len(value):
        raise PolicyFileError(f"{name} repeats a name")
    return frozenset(value)


def _object(value, name: str) -> dict:
    if type(value) is not dict:
        raise PolicyFileError(f"{name} must be an object")
    return value


def _tools(value) -> dict:
    if type(value) is not dict or set(value) != TOOL_MEMBERS:
        raise PolicyFileError("tools must have exactly control_arguments, ingestion_tool, "
                              "model_tools and trusted_only_stores")
    control = _object(value["control_arguments"], "control_arguments")
    return {
        "control_arguments": {tool: _names(arguments, f"control_arguments.{tool}")
                              for tool, arguments in control.items()},
        "ingestion_tool": _object(value["ingestion_tool"], "ingestion_tool"),
        "model_tools": _object(value["model_tools"], "model_tools"),
        "trusted_only_stores": _names(value["trusted_only_stores"], "trusted_only_stores"),
    }


def _check_owner(info, what: str) -> None:
    if info.st_mode & 0o022:
        raise PolicyFileError(f"{what} is writable by its group or others")
    if info.st_uid not in (0, os.geteuid()):
        raise PolicyFileError(f"{what} is owned by neither root nor this user")


def _check_file(info, check_permissions: bool) -> None:
    if not stat.S_ISREG(info.st_mode):
        raise PolicyFileError("the policy file is not a regular file")
    if check_permissions:
        _check_owner(info, "the policy file")


def _folders(path: Path, found: dict = None, links: list = None) -> dict:
    """R-22: every folder whose writer could change which file `path`
    opens: the one holding each part of it, and of each symlink's target.
    At most _MAX_LINKS links in all, so no chain of links can make it slow."""
    found = {} if found is None else found
    links = [0] if links is None else links
    current = Path(path.anchor)
    for part in path.parts[1:]:
        found[current] = None
        current = current / part
        if current.is_symlink():
            links[0] += 1
            if links[0] > _MAX_LINKS:
                raise PolicyFileError("the policy file path has too many symlinks")
            _folders(current.parent / current.readlink(), found, links)
            current = current.resolve()
    return found


def _check_folders(path: Path) -> None:
    try:
        folders = _folders(path)
    except (OSError, RuntimeError):  # a missing or looping link
        raise PolicyFileError("the policy file path can't be followed") from None
    for folder in folders:
        try:
            info = os.stat(folder)
        except OSError:
            raise PolicyFileError("the policy file can't be read") from None
        _check_owner(info, f"a folder above the policy file ({folder})")


def _read(path: Path, check_permissions: bool) -> bytes:
    """R-22: open once, without following a link, and check what was opened."""
    try:
        descriptor = os.open(path, _OPEN)
    except OSError:
        raise PolicyFileError("the policy file can't be read") from None
    with open(descriptor, "rb") as handle:
        try:
            _check_file(os.fstat(descriptor), check_permissions)
            return handle.read()
        except OSError:  # D-2d (R-36): every read error is a PolicyFileError
            raise PolicyFileError("the policy file can't be read") from None


def _bundle(document: dict) -> BundleConfig:
    allowed = document["allowed_models"]
    values = {
        "banned_model_digests": digest_set(document["banned_models"], "banned_models"),
        "allowed_model_digests": None if allowed is None else digest_set(allowed,
                                                                         "allowed_models"),
    }
    if document["format"] == FORMAT_V2:
        values.update(policy_id=document["policy_id"], policy_version=document["policy_version"],
                      **_tools(document["tools"]))
    try:
        return BundleConfig(**values)
    except ValueError as exc:
        raise PolicyFileError(str(exc)) from None


def load_policy_file(
    path, *, forbidden_dirs: tuple = FORBIDDEN_DIRS, check_permissions: bool | None = None
) -> BundleConfig:
    candidate = Path(path)
    if not candidate.is_absolute():
        raise PolicyFileError("the policy file path must be absolute")
    resolved = candidate.resolve()
    if inside_forbidden(resolved, forbidden_dirs):
        raise PolicyFileError("the policy file must live outside the repository")
    check = os.name == "posix" if check_permissions is None else check_permissions
    try:  # an early refusal, before the folder checks; _read checks the opened file again
        _check_file(os.stat(resolved), check)
    except OSError:
        raise PolicyFileError("the policy file can't be read") from None
    if check:
        _check_folders(candidate)
    data = _read(resolved, check)
    try:
        document = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise PolicyFileError("the policy file is not readable UTF-8 JSON") from None
    return policy_from_document(document)


def policy_from_document(document) -> BundleConfig:
    """The BundleConfig a parsed policy document gives, or PolicyFileError."""
    found = document.get("format") if type(document) is dict else None
    members = {FORMAT: MEMBERS, FORMAT_V2: MEMBERS_V2}.get(found) if type(found) is str else None
    if members is None or set(document) != members:
        raise PolicyFileError(f"the policy file must be exactly a {FORMAT} or {FORMAT_V2} "
                              "document")
    return _bundle(document)
