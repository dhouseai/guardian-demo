# component: playground_test_suite
# role: d5b_test_local_run_package_and_devcontainer
# consumes: playground/serve_local.py, tools/package/check.py, requirements-build.txt,
#           pyproject.toml, .github/workflows/ci.yml, .devcontainer/devcontainer.json
# produces: pytest_results
# db_role: none

"""D-5b (R-73, R-74): `serve_local.py` sets its own MIME types, listens on 127.0.0.1
only, keeps its cache and its site outside the repository, deletes the site when it
stops, and turns a refusal into a non-zero exit with the message; the package check
passes only the expected sdist and wheel; the build tools are hash-pinned without
`wheel`, and CI's `package` job uses them; the dev container's image is pinned by
digest. Nothing here touches the network. The real runs are in the D-5b report."""

import importlib.util
import io
import json
import re
import socket
import tarfile
import threading
import tomllib
import urllib.request
import zipfile

import pytest

from playground import build, fetch_runtime, runtime, serve_local

ROOT = build.ROOT


def test_the_mime_types_are_set_here_not_read_from_the_system():
    expected = {".mjs": "text/javascript", ".wasm": "application/wasm",
                ".json": "application/json", ".zip": "application/zip",
                ".whl": "application/zip", ".txt": "text/plain; charset=utf-8"}
    for ext, mime in expected.items():
        assert serve_local.MIME[ext] == mime
        assert serve_local.Handler.extensions_map[ext] == mime


def test_the_server_listens_on_127_0_0_1_only_with_those_types(tmp_path):
    (tmp_path / "pyodide.mjs").write_bytes(b"export {}")
    (tmp_path / "pyodide.asm.wasm").write_bytes(b"\0asm")
    server = serve_local.make_server(tmp_path, 0)
    with server:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for name, mime in (("pyodide.mjs", "text/javascript"),
                               ("pyodide.asm.wasm", "application/wasm")):
                url = f"http://127.0.0.1:{port}/{name}"
                with urllib.request.urlopen(url, timeout=10) as response:
                    assert response.headers["Content-Type"] == mime
                    assert response.headers["Cache-Control"] == "no-store"
        finally:
            server.shutdown()
            thread.join(10)


def test_a_port_in_use_is_refused_not_shared(tmp_path):
    """HTTPServer's SO_REUSEADDR would let a second server bind it on Windows (9 Dec audit)."""
    first = serve_local.make_server(tmp_path, 0)
    with first:
        with pytest.raises(OSError):
            serve_local.make_server(tmp_path, first.server_address[1]).server_close()
        with socket.socket() as other, pytest.raises(OSError):  # nor a SO_REUSEADDR socket
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            other.bind(first.server_address)


class FakeServer:
    server_address = ("127.0.0.1", 8000)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def serve_forever(self):
        raise KeyboardInterrupt  # Ctrl+C


@pytest.fixture
def world(monkeypatch, tmp_path):
    """serve_local with the fetch, the build and the server replaced; records where
    each was pointed."""
    seen = {}

    def fetch(dest, reqs, tests=False):
        seen["runtime"], seen["tests"] = dest, tests
        return {runtime.CORE_NAME: "kept"}

    def fake_build(root, core, wheel_dirs, out):
        seen["build"] = (root, core, wheel_dirs, out)
        out.mkdir()
        (out / "index.html").write_text("page")
        return {}

    def mkdtemp(prefix):
        seen["temp"] = tmp_path / "temp"
        seen["temp"].mkdir()
        return str(seen["temp"])

    monkeypatch.setattr(fetch_runtime, "fetch", fetch)
    monkeypatch.setattr(build, "build", fake_build)
    monkeypatch.setattr(serve_local.tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(serve_local, "make_server", lambda site, port: (
        seen.setdefault("served", (site, port)) and FakeServer()))
    return seen


def test_the_runtime_and_the_site_are_outside_the_repository_and_the_site_goes(world):
    assert serve_local.main([]) == 0
    assert world["runtime"] == serve_local.default_runtime()
    assert not world["runtime"].resolve().is_relative_to(ROOT)
    assert world["runtime"].name == f"pyodide-{runtime.VERSION}"
    assert world["tests"] is False  # the site's fetch, not the Pyodide set's
    root, core, wheel_dirs, out = world["build"]
    assert (root, core, wheel_dirs) == (ROOT, world["runtime"], [world["runtime"]])
    assert out == world["temp"] / "site" and world["served"] == (out, 8000)
    assert not out.resolve().is_relative_to(ROOT)
    assert not world["temp"].exists()  # deleted on Ctrl+C


def test_the_options_reach_the_fetch_and_the_server(world, tmp_path):
    assert serve_local.main(["--port", "8123", "--runtime", str(tmp_path / "rt")]) == 0
    assert world["runtime"] == tmp_path / "rt"
    assert world["served"][1] == 8123


@pytest.mark.parametrize("error, message", [
    (runtime.BuildError("the tree isn't clean (untracked files count)"),
     "SERVE STOPPED: the tree isn't clean (untracked files count)"),
    (OSError("no network"), "SERVE STOPPED: OSError: no network"),
])
def test_a_refusal_exits_non_zero_with_its_message(world, monkeypatch, capsys, error, message):
    def refuse(*args):
        raise error

    monkeypatch.setattr(build, "build", refuse)
    assert serve_local.main([]) == 1
    assert message in capsys.readouterr().err
    assert "served" not in world and not world["temp"].exists()


def test_a_busy_port_stops_with_a_message_and_the_site_goes(world, monkeypatch, capsys):
    def busy(site, port):
        raise OSError("address in use")

    monkeypatch.setattr(serve_local, "make_server", busy)
    assert serve_local.main(["--port", "8000"]) == 1
    assert "can't listen on 127.0.0.1:8000" in capsys.readouterr().err
    assert not world["temp"].exists()


@pytest.mark.parametrize("port", ["70000", "-1", "eight"])
def test_a_port_that_cant_be_one_stops_before_any_download(world, capsys, port):
    with pytest.raises(SystemExit) as stopped:
        serve_local.main(["--port", port])
    assert stopped.value.code == 2 and "--port" in capsys.readouterr().err
    assert "runtime" not in world


def test_the_build_tools_are_hash_pinned_without_wheel():
    text = (ROOT / "requirements-build.txt").read_text("utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==([0-9.]+) \\\n((?:    --hash=sha256:[0-9a-f]{64}"
                      r"(?: \\)?\n)+)", "\n".join(lines) + "\n", re.M)
    assert {name: version for name, version, _ in pins} == {
        "build": "1.6.1", "colorama": "0.4.6", "packaging": "26.4",
        "pyproject_hooks": "1.3.3", "setuptools": "84.2.1"}
    assert len(pins) + sum(block.count("\n") for *_, block in pins) == len(lines)
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["build-system"]["requires"] == ["setuptools>=77.0"]
    head = (ROOT / "pyproject.toml").read_text("utf-8").splitlines()[:5]
    assert head[0] == "# component: repository" and "shared_mimo_hub" not in "".join(head)


def test_ci_builds_the_package_from_the_pinned_tools():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    job = ci[ci.index("\n  package:\n"):]
    assert re.findall(r"uses: (\S+)@", job) == ["actions/checkout", "actions/setup-python"]
    steps = ["python -m pip install --require-hashes --no-deps -r requirements-build.txt",
             'python -m build --no-isolation --sdist --wheel --outdir "$RUNNER_TEMP/dist"',
             'python -I tools/package/check.py "$RUNNER_TEMP/dist"']
    at = [job.index(step) for step in steps]
    assert at == sorted(at)


def test_the_dev_container_image_is_pinned_by_digest():
    config = json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text("utf-8"))
    assert re.fullmatch(r"mcr\.microsoft\.com/devcontainers/python:[0-9.]+-3\.12"
                        r"@sha256:[0-9a-f]{64}", config["image"])
    assert config["postCreateCommand"] == (
        "python -m pip install --require-hashes --no-deps -r requirements-dev.txt")
    assert config["forwardPorts"] == [serve_local.DEFAULT_PORT]
    assert "features" not in config  # each feature is another download


def package_check():
    path = ROOT / "tools" / "package" / "check.py"
    spec = importlib.util.spec_from_file_location("d5b_package_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GOOD_META = ("Metadata-Version: 2.4\nName: guardian-demo\nVersion: 0.1.0\n"
             "License-Expression: Apache-2.0\nLicense-File: LICENSE\nLicense-File: NOTICE\n")
SOURCES = ["guardian/__init__.py", "guardian/a/__init__.py", "guardian/a/m.py"]
DIST_INFO = "guardian_demo-0.1.0.dist-info"


def write_dist(tmp_path, meta=GOOD_META, drop=(), extra=(), sdist_meta=None):
    root, dist = tmp_path / "root", tmp_path / "dist"
    for name in SOURCES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    dist.mkdir()
    members = {n: b"" for n in SOURCES}
    members.update({f"{DIST_INFO}/METADATA": meta.encode(),
                    f"{DIST_INFO}/licenses/LICENSE": b"l", f"{DIST_INFO}/licenses/NOTICE": b"n"})
    members.update({n: b"" for n in extra})
    with zipfile.ZipFile(dist / "guardian_demo-0.1.0-py3-none-any.whl", "w") as wheel:
        for name, data in members.items():
            if name not in drop:
                wheel.writestr(name, data)
    with tarfile.open(dist / "guardian_demo-0.1.0.tar.gz", "w:gz") as sdist:
        for name, data in {"PKG-INFO": (sdist_meta or meta).encode(),
                           "guardian/__init__.py": b""}.items():
            info = tarfile.TarInfo(f"guardian_demo-0.1.0/{name}")
            info.size = len(data)
            sdist.addfile(info, io.BytesIO(data))
    return dist, root


@pytest.mark.parametrize("change, problem", [
    ({}, None),
    ({"meta": GOOD_META.replace("2.4", "2.3")}, "Metadata-Version 2.3 < 2.4"),
    ({"meta": GOOD_META.replace("Apache-2.0", "MIT")}, "License-Expression is 'MIT'"),
    ({"meta": GOOD_META.replace("License-File: NOTICE\n", "")}, "License-File is ['LICENSE']"),
    ({"drop": ["guardian/a/m.py"]}, "missing ['guardian/a/m.py']"),
    ({"extra": ["tests/test_x.py"]}, "holds ['tests'] besides guardian/"),
    ({"extra": ["specification/x.json"]}, "holds ['specification'] besides guardian/"),
    ({"drop": [f"{DIST_INFO}/licenses/NOTICE"]}, f"no {DIST_INFO}/licenses/NOTICE"),
    ({"sdist_meta": GOOD_META.replace("Apache-2.0", "MIT")},  # the sdist alone (audit)
     "guardian_demo-0.1.0.tar.gz PKG-INFO: License-Expression is 'MIT'"),
])
def test_the_package_check_passes_only_the_expected_build(tmp_path, change, problem):
    dist, root = write_dist(tmp_path, **change)
    problems, summary = package_check().check(dist, root)
    if problem is None:
        assert problems == [] and "3 .py files in 2 packages" in summary[0]
    else:
        assert any(problem in p for p in problems), problems


def test_the_package_check_wants_one_sdist_and_one_wheel(tmp_path, capsys):
    dist, root = write_dist(tmp_path)
    (dist / "stray.txt").write_bytes(b"")  # anything else in DIST is refused (audit)
    problems, _ = package_check().check(dist, root)
    assert problems and "not one sdist and one wheel" in problems[0]
    (dist / "stray.txt").unlink()
    (dist / "guardian_demo-0.2.0-py3-none-any.whl").write_bytes(b"")
    problems, _ = package_check().check(dist, root)
    assert problems and "not one sdist and one wheel" in problems[0]
    assert package_check().main([str(dist)]) == 1
    assert "PACKAGE CHECK FAILED" in capsys.readouterr().err
