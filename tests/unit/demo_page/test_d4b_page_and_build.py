# component: playground_test_suite
# role: d4b_playground_page_and_build
# consumes: playground/index.html, playground/build.py
# produces: pytest_results
# db_role: none

"""D-4b: the page keeps nothing and talks to no one (it stores nothing, fetches only
its own files, and sends nothing), the build refuses any input it can't check,
builds from the commit as git stores it, and never replaces a folder it didn't write.
The build's own run over the real Pyodide files is checked in Chrome (D-4b report),
not here: those files aren't in the repository."""

import hashlib
import json
import re
import subprocess
import tarfile

import pytest

from playground import build

PAGE = (build.ROOT / "playground" / "index.html").read_text("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("token", [
    "localStorage", "sessionStorage", "indexedDB", "IDBFS", "document.cookie", "sendBeacon",
    "XMLHttpRequest", "WebSocket", "EventSource", "http://", "https://", "<form", "<img",
    "<iframe", "serviceWorker"])
def test_the_page_stores_nothing_and_talks_to_no_other_host(token):
    assert token.lower() not in PAGE.lower()


def test_the_page_fetches_only_its_own_files_and_says_so():
    assert re.findall(r"fetch\(([^)]*)\)", PAGE) == ["new URL(path, location.href"]
    policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', PAGE).group(1)
    for directive in ("default-src 'self'", "connect-src 'self'", "form-action 'none'",
                      "img-src 'self' data:"):
        assert directive in policy
    assert re.search(r'<textarea[^>]*autocomplete="off"', PAGE)
    assert '<link rel="icon" href="data:,">' in PAGE  # no favicon request
    for key in ("__PAGE_HASHES__", "__PYODIDE_PACKAGES__", "__WHEELS__"):
        assert PAGE.count(key) == 1
    # the lock Pyodide checks its packages against is itself checked, then passed as data
    assert 'checked("pyodide/pyodide-lock.json")' in PAGE and "lockFileContents" in PAGE
    for phrase in ("tamper-proof", "stops prompt injection", "hera"):
        assert phrase not in PAGE.lower()


def test_a_core_archive_with_another_hash_is_refused(tmp_path):
    archive = tmp_path / build.CORE_NAME
    archive.write_bytes(b"not the release")
    with pytest.raises(build.BuildError, match="doesn't match the Pyodide 314.0.0 core"):
        build.check_core(archive)


def test_a_wheel_that_doesnt_match_the_lock_is_refused(tmp_path):
    wheel = tmp_path / "attrs-1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    entry = {"file_name": wheel.name, "sha256": sha(b"wheel")}
    assert build.lock_wheel([tmp_path], entry) == b"wheel"
    with pytest.raises(build.BuildError, match="doesn't match the Pyodide lock"):
        build.lock_wheel([tmp_path], {**entry, "sha256": sha(b"another")})


def test_a_pypi_wheel_needs_a_hash_requirements_acs_pins(tmp_path):
    reqs = f"rfc8785==0.1.4 \\\n    --hash=sha256:{sha(b'pinned')}\njsonschema==4.25.1\n"
    wheel = tmp_path / "rfc8785-0.1.4-py3-none-any.whl"
    wheel.write_bytes(b"pinned")
    assert build.pypi_wheel([tmp_path], reqs, "rfc8785", "0.1.4") == (wheel.name, b"pinned")
    wheel.write_bytes(b"swapped")
    with pytest.raises(build.BuildError, match="isn't a hash requirements-acs.txt pins"):
        build.pypi_wheel([tmp_path], reqs, "rfc8785", "0.1.4")
    (tmp_path / "rfc8785-0.1.4-py2-none-any.whl").write_bytes(b"pinned")
    with pytest.raises(build.BuildError, match="2 wheels match"):
        build.pypi_wheel([tmp_path], reqs, "rfc8785", "0.1.4")


def test_the_real_requirements_pin_both_pypi_wheels():
    reqs = (build.ROOT / "requirements-acs.txt").read_text("utf-8")
    assert all(build.pinned_hashes(reqs, name, version) for name, version in build.PYPI)


def test_the_pyodide_packages_are_closed_over_depends():
    lock = {"a": {"depends": ["b"]}, "b": {"depends": ["c"]}, "c": {"depends": []},
            "d": {"depends": []}}
    assert build.closure(lock, ["a"]) == ["a", "b", "c"]


def test_the_inputs_and_the_output_must_be_outside_the_repository(tmp_path):
    with pytest.raises(build.BuildError, match="inside the repository"):
        build.check_outside(build.ROOT, tmp_path, build.ROOT / "site")
    build.check_outside(build.ROOT, tmp_path / "core", tmp_path / "site")


def _site(out, **files):
    out.mkdir()
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    listing = {name: {} for name in files}
    (out / "manifest.json").write_text(json.dumps({"listing": listing}), encoding="utf-8")


@pytest.mark.parametrize("manifest", [
    None,                                    # no manifest.json
    '{"name": "an app"}',                    # someone else's manifest.json
    json.dumps({"listing": {"index.html": {}}}),  # a site's, with a file it doesn't list
])
def test_an_output_folder_the_build_didnt_write_is_never_replaced(tmp_path, manifest):
    out = tmp_path / "site"
    out.mkdir()
    (out / "index.html").write_text("x", encoding="utf-8")
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    if manifest:
        (out / "manifest.json").write_text(manifest, encoding="utf-8")
    with pytest.raises(build.BuildError, match="isn't a site this build wrote"):
        build.build(build.ROOT, tmp_path / build.CORE_NAME, [tmp_path / "wheels"], out)
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_an_output_folder_holding_the_repository_or_an_input_is_refused(tmp_path):
    with pytest.raises(build.BuildError, match="holds"):
        build.check_replaceable(build.ROOT.parent, build.ROOT)
    with pytest.raises(build.BuildError, match="holds"):
        build.check_replaceable(tmp_path, tmp_path / "wheels")
    _site(tmp_path / "site", **{"index.html": "x"})
    build.check_replaceable(tmp_path / "site", tmp_path / "wheels")  # its own old site: fine


def test_a_failed_build_leaves_the_last_site_as_it_was(monkeypatch, tmp_path):
    out = tmp_path / "site"
    _site(out, **{"index.html": "the last site"})
    monkeypatch.setattr(build, "check_clean", lambda root: None)
    monkeypatch.setattr(build, "check_core", lambda archive: b"not a core archive")
    with pytest.raises(tarfile.TarError):
        build.build(build.ROOT, tmp_path / build.CORE_NAME, [tmp_path], out)
    assert (out / "index.html").read_text(encoding="utf-8") == "the last site"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["site"]  # no half-built folder


def test_manifest_json_has_the_same_bytes_on_any_os(tmp_path):
    manifest = {"head": "abc", "listing": {"index.html": {"bytes": 1, "sha256": "00"}}}
    build.write_manifest(tmp_path, manifest)
    data = (tmp_path / "manifest.json").read_bytes()
    assert b"\r" not in data
    assert data == json.dumps(manifest, indent=1).encode("utf-8")


def test_an_unexpected_failure_still_ends_in_build_stopped(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(build, "check_clean", lambda root: None)
    code = build.main(["--core", str(tmp_path / build.CORE_NAME),
                       "--wheels", str(tmp_path / "no-such-folder"), "--out", str(tmp_path / "s")])
    assert code == 1
    assert capsys.readouterr().err.startswith("BUILD STOPPED: FileNotFoundError")


def test_the_vendored_files_must_match_their_manifest():
    files = {"specification/v1/MANIFEST.sha256": f"{sha(b'a')}  upstream/v1/a.json\n".encode(),
             "specification/v1/a.json": b"a"}
    assert build.check_manifests(files) == 1
    with pytest.raises(build.BuildError, match="missing or doesn't match"):
        build.check_manifests({**files, "specification/v1/a.json": b"changed"})


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test",
                    "-c", "user.email=test@example.invalid", *args],
                   check=True, capture_output=True)


def test_a_dirty_tree_is_refused_untracked_files_included(tmp_path):
    _git(tmp_path, "init", "-q")
    build.check_clean(tmp_path)
    (tmp_path / "stray.txt").write_text("x", encoding="utf-8")
    with pytest.raises(build.BuildError, match="isn't clean"):
        build.check_clean(tmp_path)


def test_only_the_listed_paths_reach_the_site(tmp_path):
    """From the commit, as git stores it: a CRLF checkout gives the same bytes as an
    LF one, so a Windows build and the Ubuntu workflow's build match."""
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitattributes").write_bytes(b"* text=auto\n")
    names = ["guardian/a.py", "specification/s.json", "examples/scenes/one.json",
             "playground/__init__.py", "playground/scenes.py", "playground/tamper.py",
             "playground/scorecard.py", "playground/scorecard_scenarios.py",
             "playground/build.py", "playground/index.html", "tests/test_a.py",
             "secrets/key.txt", "README.md"]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"line one\r\nline two\r\n")
    # a scratch repository made by this test, committed so HEAD holds the files
    _git(tmp_path, "add", "--", ".gitattributes", *names)
    _git(tmp_path, "commit", "-q", "-m", "scratch")
    (tmp_path / "guardian" / "uncommitted.py").write_bytes(b"not at HEAD\n")
    files = build.committed_files(tmp_path, build.CODE_PATHS)
    assert sorted(files) == sorted(names[:8])  # build.py, the page and tests stay out
    assert set(files.values()) == {b"line one\nline two\n"}
