# component: playground_test_suite
# role: d5a_test_runtime_harness_and_ci
# consumes: playground/runtime.py, playground/fetch_runtime.py, playground/build.py,
#           tools/pyodide/prepare.py, tools/pyodide/check.py, .github/workflows/ci.yml
# produces: pytest_results
# db_role: none

"""D-5a (R-72): `fetch_runtime.py --tests` also fetches what pytest needs under Pyodide,
and without the flag the fetch is as before; the test wheels never reach the site, even
from the same folder; `tools/pyodide/prepare.py` writes nothing unless every file
matches its pin; `check.py` passes only a clean run; CI's `pyodide` job runs them in
order, with every action pinned to a commit. Nothing here touches the network. The real
runs are in the D-5a report."""

import hashlib
import importlib.util
import io
import json
import re
import tarfile

import pytest

from playground import build, fetch_runtime, notices, runtime

ROOT = build.ROOT
TOOLS = ROOT / "tools" / "pyodide"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tool(name: str):
    spec = importlib.util.spec_from_file_location(f"d5a_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WHEELS = {"a": b"wheel a", "b": b"wheel b", "t": b"wheel t", "c": b"wheel c"}
PINNED = b"pypi wheel"
PYPI_NAME = "rfc8785-0.1.4-py3-none-any.whl"
REQS = f"rfc8785==0.1.4 \\\n    --hash=sha256:{sha(PINNED)}\n"


@pytest.fixture
def lock_world(monkeypatch):
    """A core archive whose lock has a site root `a` (needs b) and a test root `t`
    (needs a and c), and a fetch that serves it; returns the core and the URLs asked."""
    lock = {name: {"depends": deps, "file_name": f"{name}-1-py3-none-any.whl",
                   "sha256": sha(WHEELS[name])}
            for name, deps in (("a", ["b"]), ("b", []), ("t", ["a", "c"]), ("c", []))}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        files = {"pyodide-lock.json": json.dumps({"packages": lock}).encode()}
        files.update({name: name.encode() for name in build.CORE_FILES[:-1]})
        for name, data in files.items():
            info = tarfile.TarInfo(f"pyodide/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    core = buf.getvalue()
    pypi_json = {"urls": [{"packagetype": "bdist_wheel", "digests": {"sha256": sha(PINNED)},
                           "filename": PYPI_NAME, "url": "https://files.example/w.whl"}]}
    served = {runtime.CORE_URL: core, "https://files.example/w.whl": PINNED,
              fetch_runtime.PYPI_JSON.format(name="rfc8785", version="0.1.4"):
                  json.dumps(pypi_json).encode()}
    served.update({runtime.CDN + f"{n}-1-py3-none-any.whl": d for n, d in WHEELS.items()})
    asked = []
    monkeypatch.setattr(fetch_runtime, "download", lambda url: asked.append(url) or served[url])
    monkeypatch.setattr(runtime, "CORE_SHA256", sha(core))
    monkeypatch.setattr(runtime, "ROOTS", ("a",))
    monkeypatch.setattr(runtime, "TEST_ROOTS", ("t",))
    monkeypatch.setattr(runtime, "PYPI", (("rfc8785", "0.1.4"),))
    return {"core": core, "asked": asked}


def test_the_test_roots_are_pytest_alone_and_apart_from_the_sites():
    assert runtime.TEST_ROOTS == ("pytest",)
    assert not set(runtime.TEST_ROOTS) & set(runtime.ROOTS)
    for module in ("build.py", "notices.py"):  # the site never reads them
        assert "TEST_ROOTS" not in (ROOT / "playground" / module).read_text("utf-8")


def test_without_the_flag_the_fetch_is_the_sites(lock_world, tmp_path):
    got = fetch_runtime.fetch(tmp_path, REQS)
    assert sorted(got) == sorted([runtime.CORE_NAME, "a-1-py3-none-any.whl",
                                  "b-1-py3-none-any.whl", PYPI_NAME])
    assert not [url for url in lock_world["asked"] if "/t-1-" in url or "/c-1-" in url]


def test_the_flag_adds_the_test_roots_closure_each_checked(lock_world, tmp_path):
    got = fetch_runtime.fetch(tmp_path, REQS, tests=True)
    assert sorted(got) == sorted([runtime.CORE_NAME, PYPI_NAME] +
                                 [f"{n}-1-py3-none-any.whl" for n in "abct"])
    (tmp_path / "c-1-py3-none-any.whl").write_bytes(b"stale")
    assert fetch_runtime.fetch(tmp_path, REQS, tests=True)["c-1-py3-none-any.whl"] == "fetched"


def test_the_command_line_flag_reaches_the_fetch(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(fetch_runtime, "fetch",
                        lambda dest, reqs, tests=False: seen.append(tests) or {})
    assert fetch_runtime.main(["--dest", str(tmp_path)]) == 0
    assert fetch_runtime.main(["--dest", str(tmp_path), "--tests"]) == 0
    assert seen == [False, True]


def site_from(folder, core, monkeypatch, tmp_path, name):
    """build.write_site over `folder`, with git and the licence notices replaced."""
    page = {"playground/index.html": b"<p>__PYODIDE_PACKAGES__ __WHEELS__</p>",
            "requirements-acs.txt": REQS.encode()}
    monkeypatch.setattr(build, "committed_files", lambda root, paths: (
        page if paths == build.PAGE_INPUTS else {"guardian/x.py": b"x = 1\n"}))
    monkeypatch.setattr(build, "git", lambda root, *args, stdin=b"": b"0" * 40 + b"\n")
    monkeypatch.setattr(notices, "notices", lambda texts, wheels: "\n".join(wheels).encode())
    monkeypatch.setattr(build, "ROOTS", ("a",))
    monkeypatch.setattr(build, "PYPI", (("rfc8785", "0.1.4"),))
    site = tmp_path / name
    site.mkdir()
    build.write_site(ROOT, core, [folder], site)
    return {p.relative_to(site).as_posix(): p.read_bytes() for p in site.rglob("*") if p.is_file()}


def test_the_test_wheels_beside_the_sites_change_no_byte_of_it(lock_world, monkeypatch, tmp_path):
    """build.py picks each wheel by its lock name or `name-version-` prefix, so the
    folder `--tests` filled gives the same site as the folder the site's fetch filled."""
    plain, with_tests = tmp_path / "plain", tmp_path / "tests"
    fetch_runtime.fetch(plain, REQS)
    fetch_runtime.fetch(with_tests, REQS, tests=True)
    assert len(list(with_tests.iterdir())) == len(list(plain.iterdir())) + 2
    one = site_from(plain, lock_world["core"], monkeypatch, tmp_path, "site1")
    two = site_from(with_tests, lock_world["core"], monkeypatch, tmp_path, "site2")
    assert one == two
    assert "pyodide/t-1-py3-none-any.whl" not in one and "pyodide/a-1-py3-none-any.whl" in one


def test_a_test_wheel_sharing_a_sites_prefix_stops_the_build(lock_world, monkeypatch, tmp_path):
    """The limit of picking by prefix: a second rfc8785 0.1.4 wheel is refused, not chosen."""
    fetch_runtime.fetch(tmp_path / "rt", REQS, tests=True)
    (tmp_path / "rt" / "rfc8785-0.1.4-py2-none-any.whl").write_bytes(b"other")
    with pytest.raises(runtime.BuildError, match="2 wheels match rfc8785-0.1.4-"):
        site_from(tmp_path / "rt", lock_world["core"], monkeypatch, tmp_path, "site")


def test_prepare_unpacks_the_core_and_every_checked_wheel(lock_world, tmp_path):
    prepare = tool("prepare")
    fetch_runtime.fetch(tmp_path / "rt", REQS, tests=True)
    done = prepare.prepare(tmp_path / "rt", tmp_path / "out", REQS)
    assert done["pyodide"] == [f"{n}-1-py3-none-any.whl" for n in "abct"]
    out = tmp_path / "out"
    assert (out / "pyodide" / "pyodide.mjs").read_bytes() == b"pyodide.mjs"
    assert (out / "pyodide" / "t-1-py3-none-any.whl").read_bytes() == WHEELS["t"]
    assert [p.name for p in (out / "wheels").iterdir()] == [PYPI_NAME]
    assert json.loads((out / "packages.json").read_text("utf-8")) == ["a", "t"]


@pytest.mark.parametrize("spoil, message", [
    (runtime.CORE_NAME, "doesn't match the Pyodide core archive"),
    ("c-1-py3-none-any.whl", "c-1-py3-none-any.whl doesn't match the Pyodide lock"),
    (PYPI_NAME, "0 pinned rfc8785 0.1.4 wheels"),
])
def test_prepare_writes_nothing_unless_every_file_matches(lock_world, tmp_path, spoil, message):
    prepare = tool("prepare")
    fetch_runtime.fetch(tmp_path / "rt", REQS, tests=True)
    (tmp_path / "rt" / spoil).write_bytes(b"swapped")
    with pytest.raises(runtime.BuildError, match=message):
        prepare.prepare(tmp_path / "rt", tmp_path / "out", REQS)
    assert not (tmp_path / "out").exists()


def test_prepare_writes_the_bytes_it_checked_not_the_files_again(lock_world, tmp_path,
                                                                 monkeypatch):
    """A file swapped after the check changes nothing (the 9 Dec ai-audit)."""
    prepare = tool("prepare")
    rt = tmp_path / "rt"
    fetch_runtime.fetch(rt, REQS, tests=True)
    real_checked = prepare.checked

    def checked_then_swapped(runtime_dir, reqs):
        found = real_checked(runtime_dir, reqs)
        (runtime_dir / runtime.CORE_NAME).write_bytes(b"swapped core")
        (runtime_dir / PYPI_NAME).write_bytes(b"swapped wheel")
        return found

    monkeypatch.setattr(prepare, "checked", checked_then_swapped)
    prepare.prepare(rt, tmp_path / "out", REQS)
    assert (tmp_path / "out" / "pyodide" / "pyodide.mjs").read_bytes() == b"pyodide.mjs"
    assert (tmp_path / "out" / "wheels" / PYPI_NAME).read_bytes() == PINNED


def test_prepare_wants_a_new_folder_outside_the_repository(tmp_path):
    prepare = tool("prepare")
    with pytest.raises(runtime.BuildError, match="inside the repository"):
        prepare.prepare(tmp_path, ROOT / "prepared", "")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "left.txt").write_text("x")
    with pytest.raises(runtime.BuildError, match="isn't a new or empty folder"):
        prepare.prepare(tmp_path, tmp_path / "out", "")


CLEAN = {"node": "v25.6.1", "fetchLog": [], "newDistFiles": [], "error": None,
         "resultError": None, "result": {"exit": 0, "counts": {"passed": 2}, "errors": {}}}


@pytest.mark.parametrize("change, problem", [
    ({}, None),
    ({"fetchLog": ["https://x"]}, "fetchLog isn't empty"),
    ({"newDistFiles": ["x.whl"]}, "newDistFiles isn't empty"),
    ({"loadErrors": ["no pytest"], "result": None}, "loadErrors"),
    ({"result": {"exit": 1, "counts": {"passed": 1, "failed": 1}, "errors": {"t": []}}},
     "pytest exited 1"),
    ({"result": {"exit": 2, "counts": {}, "errors": {"tests/x.py": ["collect"]}}}, "errors"),
    ({"result": "not json"}, "no test result"),
])
def test_check_passes_only_a_clean_run(change, problem, tmp_path, capsys):
    check = tool("check")
    path = tmp_path / "result.json"
    path.write_text(json.dumps({**CLEAN, **change}), encoding="utf-8")
    assert check.main([str(path)]) == (0 if problem is None else 1)
    if problem:
        assert problem in capsys.readouterr().err


def test_ci_runs_the_pyodide_set_with_every_action_pinned():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    uses = re.findall(r"uses: (\S+)@(\S+) # (v\S+)", ci)
    assert ci.count("uses:") == len(uses)
    assert all(re.fullmatch(r"[0-9a-f]{40}", pin) for _, pin, _ in uses)
    jobs = re.findall(r"^  ([a-z-]+):\n    runs-on: ubuntu-latest\n", ci, re.M)
    assert jobs == ["lint-imports", "tests", "pyodide", "package"]  # D-5b added package
    for action in ("actions/checkout", "actions/setup-python"):  # one line, in every job
        assert len({u for u in uses if u[0] == action}) == 1
        assert sum(u[0] == action for u in uses) == len(jobs)
    job = ci[ci.index("\n  pyodide:\n"):ci.index("\n  package:\n")]
    assert re.findall(r"uses: (\S+)@", job) == [
        "actions/checkout", "actions/setup-python", "actions/setup-node"]
    assert 'node-version: "26.13.1"' in job  # Node 26 LTS (R-80, D-5b)
    steps = ['playground/fetch_runtime.py --tests --dest "$RUNNER_TEMP/runtime"',
             'tools/pyodide/prepare.py --runtime "$RUNNER_TEMP/runtime" '
             '--out "$RUNNER_TEMP/pyodide"',
             'node tools/pyodide/run.mjs "$RUNNER_TEMP/pyodide" . tools/pyodide/run_suite.py',
             'tools/pyodide/check.py "$RUNNER_TEMP/pyodide-result.json"']
    at = [job.index(step) for step in steps]
    assert at == sorted(at)
    assert runtime.VERSION not in ci
