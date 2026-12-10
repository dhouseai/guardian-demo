# component: hera_test_suite
# role: d3d_browser_imports
# consumes: guardian/shared/acs_client/agbom.py
# produces: none
# db_role: none

"""D-3d (R-55): the AgBOM builder imports nothing that needs redis, so the browser
tests' data (`build_agbom`) imports under Pyodide. Only `resolve_worker` reaches the
model host's client, the hardware scheduler and redis, and it imports them itself."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from guardian.shared.llm_endpoints import MODEL_HOST_TOKEN_ENV, MODEL_HOST_URL_ENV

REPO = Path(__file__).resolve().parents[3]
HEAVY = ("redis", "guardian.shared.gpu_lease", "guardian.shared.hardware_scheduler",
         "guardian.shared.model_host.client")


@pytest.mark.no_acs_guardian
@pytest.mark.skipif(sys.platform == "emscripten",
                    reason="no subprocess under Pyodide; there the browser tests' own "
                           "import of agbom is the check, since redis is absent")
def test_importing_agbom_loads_no_redis_or_hardware_module():
    code = ("import sys; import guardian.shared.acs_client.agbom as a; print(a.__file__); "
            f"print([m for m in {HEAVY!r} if m in sys.modules])")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                          text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    where, loaded = done.stdout.splitlines()
    assert Path(where).resolve().is_relative_to(REPO), where
    assert loaded == "[]"


@pytest.mark.no_acs_guardian
def test_agbom_imports_with_the_model_host_and_redis_blocked(monkeypatch):
    """In this interpreter (Pyodide too), whether or not redis is installed: with the
    heavy modules made unimportable, agbom still imports."""
    from guardian.shared import acs_client

    name = "guardian.shared.acs_client.agbom"
    monkeypatch.setattr(acs_client, "agbom", importlib.import_module(name))
    monkeypatch.delitem(sys.modules, name)
    for heavy in HEAVY:
        monkeypatch.setitem(sys.modules, heavy, None)
    fresh = importlib.import_module(name)
    assert callable(fresh.build_agbom)


@pytest.mark.no_acs_guardian
@pytest.mark.skipif(sys.platform == "emscripten",
                    reason="the model host's client needs redis, which Pyodide hasn't got; "
                           "the blocked-import test is the check there")
def test_resolve_worker_still_reaches_the_model_host(monkeypatch):
    from guardian.shared.acs_client import agbom
    from guardian.shared.acs_client.provenance import ProvenanceFactory
    from guardian.shared.model_host import client

    seen = []

    def role_model(url, role, token):
        seen.append((url, role, token))
        raise RuntimeError("stop here")

    monkeypatch.setattr(client, "role_model", role_model)
    monkeypatch.setenv(MODEL_HOST_URL_ENV, "http://127.0.0.1:1/")
    monkeypatch.delenv(MODEL_HOST_TOKEN_ENV, raising=False)
    with pytest.raises(RuntimeError, match="stop here"):
        agbom.resolve_worker(ProvenanceFactory())
    assert seen == [("http://127.0.0.1:1/", "worker", None)]
