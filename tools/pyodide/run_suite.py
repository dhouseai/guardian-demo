# component: pyodide_test_harness
# role: pyodide_test_set
# consumes: /repo and /wheels, which tools/pyodide/run.mjs copies in
# produces: a JSON string: every test's outcome, the failures' last error lines, the time
# db_role: none

"""The Pyodide test set (the browser mode, D-3d R-54; D-5a R-72), run inside Pyodide by
tools/pyodide/run.mjs with the repository's own root conftest, which reads
tests/pyodide_skips.py. Nothing in the repository changes: run.mjs copies it in.

    node tools/pyodide/run.mjs PREPARED . tools/pyodide/run_suite.py RESULT.json
    python -I tools/pyodide/check.py RESULT.json"""
import contextlib
import io
import json
import os
import site
import sys
import time
import zipfile

sp = site.getsitepackages()[0]
for w in sorted(os.listdir("/wheels")):
    with zipfile.ZipFile("/wheels/" + w) as z:
        z.extractall(sp)
sys.path.insert(0, "/repo")
os.chdir("/repo")

import pytest  # noqa: E402

TARGETS = ["tests/unit/acs_guardian", "tests/unit/acs_client", "tests/unit/browser",
           "tests/unit/demo_page",
           "tests/unit/shared/test_m24_fit_estimate.py",
           "tests/unit/shared/test_m24_fit_gguf_metadata.py"]


class Rec:
    def __init__(self):
        self.out, self.errors, self.skips, self.root, self.inifile = {}, {}, {}, None, None
        self.where = {}

    def pytest_collection_finish(self, session):
        self.root = str(session.config.rootpath)
        self.inifile = str(session.config.inipath)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            prev = self.out.get(report.nodeid)
            if prev in (None, "passed"):
                self.out[report.nodeid] = report.outcome
            if report.failed:
                lines = [ln for ln in str(report.longrepr).splitlines() if ln.startswith("E ")]
                self.errors[report.nodeid] = [report.when] + lines[-3:]
                try:
                    where = [f"{e.reprfileloc.path}:{e.reprfileloc.lineno}"
                             for e in report.longrepr.reprtraceback.reprentries
                             if getattr(e, "reprfileloc", None)]
                except AttributeError:
                    where = []
                self.where[report.nodeid] = [w.replace("/repo/", "") for w in where]
            if report.skipped:
                self.skips[report.nodeid] = str(report.longrepr)[-160:]

    def pytest_collectreport(self, report):
        if report.failed:
            lines = [ln for ln in str(report.longrepr).splitlines() if ln.startswith("E ")]
            self.errors[report.nodeid] = ["collect"] + lines[-3:]


rec = Rec()
buf = io.StringIO()
t0 = time.perf_counter()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    code = pytest.main(["-q", "-p", "no:cacheprovider", *TARGETS], plugins=[rec])
elapsed = time.perf_counter() - t0

counts = {}
for o in rec.out.values():
    counts[o] = counts.get(o, 0) + 1
json.dumps({"pytest": pytest.__version__, "exit": int(code), "seconds": round(elapsed, 2),
            "rootdir": rec.root, "inifile": rec.inifile, "counts": counts,
            "outcomes": rec.out, "errors": rec.errors, "where": rec.where, "skips": rec.skips,
            "tail": buf.getvalue()[-600:]})
