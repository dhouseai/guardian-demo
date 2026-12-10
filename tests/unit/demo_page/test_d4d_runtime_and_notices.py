# component: playground_test_suite
# role: d4d_runtime_fetch_notices_and_workflow
# consumes: playground/runtime.py, playground/fetch_runtime.py, playground/notices.py,
#           playground/licences/, playground/index.html, .github/workflows/pages.yml
# produces: pytest_results
# db_role: none

"""D-4d: the fetch writes only files that match their pins and keeps those it has;
the build and the fetch share one set of pins; the site's licence notices come from
committed texts checked by hash and from each wheel, and stop the build if one is
missing; the Pages workflow runs only by hand, with every action pinned to a commit.
Nothing here touches the network: `download` is replaced. The real fetch and build
are run in the D-4d report, not here."""

import hashlib
import io
import json
import pathlib
import re
import tarfile
import zipfile

import pytest

from playground import build, fetch_runtime, notices, runtime

ROOT = build.ROOT
PAGE = (ROOT / "playground" / "index.html").read_text("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_the_pins_live_in_runtime_py_only():
    for module in ("build.py", "fetch_runtime.py", "notices.py"):
        assert runtime.CORE_SHA256 not in (ROOT / "playground" / module).read_text("utf-8")
    assert (build.CORE_SHA256, build.ROOTS, build.PYPI) == (
        runtime.CORE_SHA256, runtime.ROOTS, runtime.PYPI)
    assert build.BuildError is runtime.BuildError


def test_code_zip_records_no_trace_of_the_machine_that_built_it():
    """D-4d found one commit giving two code.zips: ZipInfo records the host OS, 0 on
    Windows and 3 on Ubuntu. Pinned, the bytes depend only on the files."""
    data = build.code_zip({"a.py": b"a\n", "b/c.json": b"{}\n"})
    infos = zipfile.ZipFile(io.BytesIO(data)).infolist()
    assert [(i.create_system, i.external_attr, i.date_time) for i in infos] == [
        (3, 0o600 << 16, build.ZIP_TIME)] * 2  # writestr's mode, on any platform


@pytest.fixture
def mirror(monkeypatch):
    """A fake core archive (lock: a depends on b), two Pyodide wheels, one PyPI wheel
    and PyPI's JSON for it; `download` serves them and records each URL asked for."""
    wheel_a, wheel_b, pinned = b"wheel a", b"wheel b", b"pypi wheel"
    lock = {"packages": {
        "a": {"depends": ["b"], "file_name": "a-1-py3-none-any.whl", "sha256": sha(wheel_a)},
        "b": {"depends": [], "file_name": "b-1-py3-none-any.whl", "sha256": sha(wheel_b)}}}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        data = json.dumps(lock).encode()
        info = tarfile.TarInfo("pyodide/pyodide-lock.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    core = buf.getvalue()
    wheel_url = "https://files.example/rfc8785-0.1.4-py3-none-any.whl"
    pypi = {"urls": [
        {"packagetype": "sdist", "digests": {"sha256": sha(pinned)}, "filename": "x.tar.gz",
         "url": "https://files.example/x.tar.gz"},
        {"packagetype": "bdist_wheel", "digests": {"sha256": sha(pinned)},
         "filename": "rfc8785-0.1.4-py3-none-any.whl", "url": wheel_url}]}
    served = {runtime.CORE_URL: core,
              runtime.CDN + "a-1-py3-none-any.whl": wheel_a,
              runtime.CDN + "b-1-py3-none-any.whl": wheel_b,
              fetch_runtime.PYPI_JSON.format(name="rfc8785", version="0.1.4"):
                  json.dumps(pypi).encode(),
              wheel_url: pinned}
    asked = []

    def download(url):
        asked.append(url)
        return served[url]

    monkeypatch.setattr(runtime, "CORE_SHA256", sha(core))
    monkeypatch.setattr(runtime, "ROOTS", ("a",))
    monkeypatch.setattr(runtime, "PYPI", (("rfc8785", "0.1.4"),))
    monkeypatch.setattr(fetch_runtime, "download", download)
    reqs = f"rfc8785==0.1.4 \\\n    --hash=sha256:{sha(pinned)}\n"
    return {"served": served, "asked": asked, "reqs": reqs, "pypi": pypi}


def test_the_fetch_gets_each_file_once_and_then_keeps_it(mirror, tmp_path):
    got = fetch_runtime.fetch(tmp_path / "runtime", mirror["reqs"])
    assert got == {runtime.CORE_NAME: "fetched", "a-1-py3-none-any.whl": "fetched",
                   "b-1-py3-none-any.whl": "fetched", "rfc8785-0.1.4-py3-none-any.whl": "fetched"}
    assert len(mirror["asked"]) == 5  # the core, two wheels, PyPI's JSON, the PyPI wheel
    mirror["asked"].clear()
    again = fetch_runtime.fetch(tmp_path / "runtime", mirror["reqs"])
    assert set(again.values()) == {"kept"} and mirror["asked"] == []  # no network at all
    assert sorted(p.name for p in (tmp_path / "runtime").iterdir()) == sorted(got)


def test_a_download_that_doesnt_match_is_never_written(mirror, tmp_path, monkeypatch):
    """Not even for a moment: a write-then-check-then-delete would pass a test that only
    looks at the folder afterwards (the 8 Dec ai-audit showed it), so every write is seen."""
    swapped = b"swapped on the CDN"
    mirror["served"][runtime.CDN + "b-1-py3-none-any.whl"] = swapped
    written, write_bytes = [], pathlib.Path.write_bytes

    def seen(path, data):
        written.append(data)
        return write_bytes(path, data)

    monkeypatch.setattr(pathlib.Path, "write_bytes", seen)
    with pytest.raises(runtime.BuildError, match="b-1-py3-none-any.whl gave sha256"):
        fetch_runtime.fetch(tmp_path, mirror["reqs"])
    assert swapped not in written and len(written) == 2  # the core and wheel a only
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([runtime.CORE_NAME,
                                                                 "a-1-py3-none-any.whl"])


def test_a_kept_file_that_no_longer_matches_is_fetched_again(mirror, tmp_path):
    (tmp_path / "a-1-py3-none-any.whl").write_bytes(b"stale")
    assert fetch_runtime.fetch(tmp_path, mirror["reqs"])["a-1-py3-none-any.whl"] == "fetched"
    assert (tmp_path / "a-1-py3-none-any.whl").read_bytes() == b"wheel a"


@pytest.mark.parametrize("file_name", ["../rfc8785-0.1.4-py3-none-any.whl",
                                       "other-0.1.4-py3-none-any.whl"])
def test_pypi_must_name_its_wheel_plainly(mirror, tmp_path, file_name):
    mirror["pypi"]["urls"][1]["filename"] = file_name
    url = fetch_runtime.PYPI_JSON.format(name="rfc8785", version="0.1.4")
    mirror["served"][url] = json.dumps(mirror["pypi"]).encode()
    with pytest.raises(runtime.BuildError, match="isn't a rfc8785 0.1.4 wheel"):
        fetch_runtime.fetch(tmp_path, mirror["reqs"])


def test_pypi_must_list_exactly_one_pinned_wheel(mirror, tmp_path):
    with pytest.raises(runtime.BuildError, match="pins no hash"):
        fetch_runtime.fetch(tmp_path, "rfc8785==0.1.4\n")
    with pytest.raises(runtime.BuildError, match="lists 0 pinned wheels"):
        fetch_runtime.fetch(tmp_path, f"rfc8785==0.1.4 \\\n    --hash=sha256:{sha(b'x')}\n")


def test_the_download_folder_must_be_outside_the_repository():
    with pytest.raises(runtime.BuildError, match="inside the repository"):
        fetch_runtime.fetch(ROOT / "runtime", "")


def test_a_network_failure_ends_in_fetch_stopped(monkeypatch, tmp_path, capsys):
    def offline(url):
        raise OSError("no route to host")

    monkeypatch.setattr(fetch_runtime, "download", offline)
    assert fetch_runtime.main(["--dest", str(tmp_path)]) == 1
    assert capsys.readouterr().err.startswith("FETCH STOPPED: OSError: no route to host")


def committed_texts() -> dict:
    folder = ROOT / notices.LICENCES
    return {f"{notices.LICENCES}/{p.name}": p.read_bytes() for p in folder.iterdir()}


def test_every_runtime_licence_text_is_kept_as_read():
    texts = committed_texts()
    assert set(texts) == {f"{notices.LICENCES}/{entry[3]}" for entry in notices.RUNTIME}
    for _title, _licence, _where, name, source, digest in notices.RUNTIME:
        assert sha(texts[f"{notices.LICENCES}/{name}"]) == digest, source
    attributes = (ROOT / ".gitattributes").read_text("utf-8")
    assert f"{notices.LICENCES}/** -text" in attributes  # bytes as read, on any checkout


def fake_wheel(metadata: str, **files) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as wheel:
        wheel.writestr("x-1.dist-info/METADATA", metadata)
        for name, text in files.items():
            wheel.writestr(f"x-1.dist-info/{name}", text)
    return buf.getvalue()


def test_each_wheel_licence_is_read_from_the_wheel():
    mit = fake_wheel("Name: x\nVersion: 1\nLicense-Expression: MIT\n",
                     **{"licenses/LICENSE": "MIT text\n"})
    old = fake_wheel("Name: y\nVersion: 2\nClassifier: License :: OSI Approved :: Apache "
                     "Software License\n", LICENSE="Apache text\n")
    out = notices.notices(committed_texts(), {"wheels/x.whl": mit, "pyodide/y.whl": old,
                                              "pyodide/z.whl": mit}).decode("utf-8")
    assert "x 1\nLicence: MIT\nIn this site: wheels/x.whl" in out
    assert "y 2\nLicence: Apache Software License\nIn this site: pyodide/y.whl" in out
    assert out.count("MIT text") == 1 and "The same text as for x 1, above." in out
    assert out.count("Mozilla Public License Version 2.0\n=====") == 1  # Pyodide's, once


@pytest.mark.parametrize("extra, stated", [
    ("Classifier: License :: OSI Approved :: MIT License\n", "MIT License"),
    ("", "as in the text below"),
], ids=["classifier", "no-classifier"])
def test_a_whole_licence_text_in_the_license_field_isnt_used_as_its_name(extra, stated):
    """Its first line would be a copyright line, not a licence's name (8 Dec ai-audit)."""
    wheel = fake_wheel("Name: x\nVersion: 1\nLicense: Copyright (c) 2020 Someone\n"
                       "        \n        Permission is hereby granted, free of charge\n" + extra,
                       LICENSE="text")
    assert notices.wheel_licence("wheels/x.whl", wheel)[1] == stated


def test_a_pyodide_bump_stops_the_build_until_the_notices_are_read_again(monkeypatch):
    monkeypatch.setattr(runtime, "VERSION", "315.0.0")
    with pytest.raises(runtime.BuildError, match="serves Pyodide 315.0.0, but notices.RUNTIME"):
        notices.notices(committed_texts(), {})


def test_core_may_be_the_folder_fetch_runtime_fills(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(build, "check_outside", lambda root, core, *rest: seen.append(core))
    monkeypatch.setattr(build, "check_replaceable", lambda *a: None)
    monkeypatch.setattr(build, "check_clean", lambda root: None)
    with pytest.raises(FileNotFoundError):  # stops at reading the (absent) archive
        build.build(ROOT, tmp_path, [tmp_path], tmp_path / "site")
    assert seen == [tmp_path / runtime.CORE_NAME]


@pytest.mark.parametrize("metadata, files", [
    ("Name: x\nVersion: 1\n", {"LICENSE": "text"}),            # no licence stated
    ("Name: x\nVersion: 1\nLicense-Expression: MIT\n", {}),    # no licence file
])
def test_a_wheel_without_its_licence_stops_the_build(metadata, files):
    with pytest.raises(runtime.BuildError, match="states no licence or carries no licence"):
        notices.notices(committed_texts(), {"wheels/x.whl": fake_wheel(metadata, **files)})


def test_a_changed_missing_or_unlisted_licence_text_stops_the_build():
    texts = committed_texts()
    name = f"{notices.LICENCES}/zlib-LICENSE"
    with pytest.raises(runtime.BuildError, match="isn't the text read from"):
        notices.notices({**texts, name: texts[name] + b"edited"}, {})
    with pytest.raises(runtime.BuildError, match="exactly the texts"):
        notices.notices({k: v for k, v in texts.items() if k != name}, {})
    with pytest.raises(runtime.BuildError, match="exactly the texts"):
        notices.notices({**texts, f"{notices.LICENCES}/extra.txt": b"x"}, {})


def test_the_page_links_the_notices_on_its_own_host():
    assert '<a href="THIRD_PARTY_NOTICES.txt">' in PAGE


def test_the_pages_workflow_runs_only_by_hand_with_every_action_pinned():
    WORKFLOW = (ROOT / ".github" / "workflows" / "pages.yml").read_text("utf-8")
    assert re.search(r"^on:\n  workflow_dispatch:\n\n", WORKFLOW, re.M)
    for trigger in ("push:", "pull_request", "schedule:", "workflow_run", "release:"):
        assert trigger not in WORKFLOW
    uses = re.findall(r"uses: (\S+)@(\S+) # (v\S+)", WORKFLOW)
    assert [u[0] for u in uses] == ["actions/checkout", "actions/setup-python",
                                    "actions/upload-pages-artifact", "actions/deploy-pages"]
    assert all(re.fullmatch(r"[0-9a-f]{40}", u[1]) for u in uses)
    assert WORKFLOW.count("uses:") == len(uses)
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    for action, pin, tag in uses[:2]:  # the same checkout and setup-python as ci.yml
        assert f"uses: {action}@{pin} # {tag}" in ci
    assert re.search(r"^permissions:\n  contents: read\n", WORKFLOW, re.M)
    assert "pages: write" in WORKFLOW and "id-token: write" in WORKFLOW
    fetch = WORKFLOW.index("playground/fetch_runtime.py --dest \"$RUNNER_TEMP/runtime\"")
    assert fetch < WORKFLOW.index("python -I playground/build.py")
    assert '--core "$RUNNER_TEMP/runtime"' in WORKFLOW and '--out "$RUNNER_TEMP/_site"' in WORKFLOW
    assert runtime.VERSION not in WORKFLOW  # the version lives in runtime.py alone
