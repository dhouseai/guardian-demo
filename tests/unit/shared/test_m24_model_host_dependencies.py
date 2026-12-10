# component: m24_test_suite
# role: model_host_dependency_verification
# consumes: pyproject.toml, guardian/shared/*_pb2.py
# produces: pytest_m24_model_host_dependency_results
# db_role: none

"""HERA-024 Linux validation, O1: the model host's run-time dependencies.

A Linux host with only redis and nvidia-ml-py started and served, then failed
every fit check when recording it (No module named 'google'): the fit
registry's lock then came from a module that imported protobuf (its
replacement, state_lock.py, imports none). pyproject's model-host extra
declares all three. The cases that ran the host's paths in a blocked-import subprocess
went with the model host's server half (D-0); these check the declaration.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXTRA = "model-host"


def declared() -> list:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return project["optional-dependencies"][EXTRA]


def names(requirements) -> list:
    return [re.match(r"[A-Za-z0-9_.-]+", r).group(0) for r in requirements]


def test_the_model_host_extra_declares_redis_protobuf_and_nvml():
    assert sorted(names(declared())) == ["nvidia-ml-py", "protobuf", "redis"]


def test_the_protobuf_floor_covers_the_generated_modules():
    floor = next(r for r in declared() if r.startswith("protobuf"))
    low = tuple(int(n) for n in re.search(r">=([\d.]+)", floor).group(1).split("."))
    for pb2 in (ROOT / "guardian" / "shared").glob("*_pb2.py"):
        version = re.search(r"Protobuf Python Version: ([\d.]+)", pb2.read_text(encoding="utf-8"))
        if version:
            gencode = tuple(int(n) for n in version.group(1).split("."))
            assert low >= gencode[:2], f"{pb2.name} needs protobuf {version.group(1)}"
            assert f"<{gencode[0] + 1}" in floor  # the runtime must share the gencode's major
