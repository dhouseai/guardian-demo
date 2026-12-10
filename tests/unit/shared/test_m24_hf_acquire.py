# component: m24_test_suite
# role: hugging_face_acquisition_verification
# consumes: guardian/shared/model_fit/hf_hub.py, guardian/shared/model_fit/model_acquire.py,
#           tests/unit/shared/gguf_fixtures.py
# produces: pytest_m24_sub5_bug1_sub7_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SUB-7: Hugging Face acquisition. The Hub is faked in
memory. A multi-GB model is a real GGUF header followed by zeros that are
never stored, so estimates and suggestions run at real sizes without the
bytes."""

import hashlib
import io
import json
import urllib.error
import urllib.parse
import urllib.request

import pytest

from guardian.shared.model_fit import hf_hub
from guardian.shared.model_fit import model_acquire as acq
from guardian.shared.model_fit.fit_estimate import (
    VERDICT_BORDERLINE,
    VERDICT_CLEARLY_FITS,
    VERDICT_CLEARLY_TOO_BIG,
    classify,
    estimate,
    model_shape,
    reservation_mb,
)
from guardian.shared.model_fit.gguf_metadata import GgufError, read_gguf
from guardian.shared.model_fit.hf_hub import (
    HubAccessDenied,
    HubClient,
    HubError,
    HubFile,
    HubNotFound,
)
from tests.unit.shared.gguf_fixtures import gguf_bytes, meta, tensor

REPO = "org/Model-GGUF"
COMMIT = "a" * 40
F32, F16, Q8_0 = 0, 1, 8

# --- a fake Hub ----------------------------------------------------------------


class Blob:
    """A file: prefix, then zeros up to size (never materialised)."""

    def __init__(self, prefix: bytes, size: int = None, sha256: str = None):
        self.prefix, self.size = prefix, len(prefix) if size is None else size
        self.sha256 = sha256 or hashlib.sha256(prefix + str(self.size).encode()).hexdigest()

    @classmethod
    def real(cls, data: bytes) -> "Blob":
        return cls(data, sha256=hashlib.sha256(data).hexdigest())

    def read(self, start: int, end: int) -> bytes:
        end = min(end, self.size)
        head = self.prefix[start:end]
        return head + b"\0" * (end - start - len(head))


class Response(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200):
        super().__init__(data)
        self.status = status


class FakeHub:
    def __init__(self, files=None, ranges=True, **repo_fields):
        self.files = dict(files or {})
        self.repo_fields = repo_fields
        self.ranges = ranges
        self.search_results = []
        self.errors = {}  # URL fragment -> (HTTP status, X-Error-Code)
        self.requests = []

    def repo_json(self):
        siblings = [{"rfilename": "README.md", "size": 10}, {"rfilename": "raw.gguf", "size": 9}]
        for path, blob in self.files.items():
            lfs = {"sha256": blob.sha256, "size": blob.size, "pointerSize": 134}
            siblings.append({"rfilename": path, "size": blob.size, "lfs": lfs})
        data = {"id": REPO, "sha": COMMIT, "gated": False, "private": False, "tags": []}
        data["cardData"] = {"license": "apache-2.0", "license_link": "https://example/LICENSE"}
        data.update(self.repo_fields, siblings=siblings)
        return data

    def open(self, request, timeout=None):
        url, headers = request.full_url, dict(request.header_items())
        self.requests.append((url, headers))
        for fragment, (status, code) in self.errors.items():
            if fragment in url:
                raise urllib.error.HTTPError(
                    url, status, "err", {"X-Error-Code": code, "X-Error-Message": "no"}, None
                )
        path = urllib.parse.urlsplit(url).path
        if path == "/api/models":
            return Response(json.dumps(self.search_results).encode())
        if path.startswith("/api/models/"):
            return Response(json.dumps(self.repo_json()).encode())
        _, rest = path.lstrip("/").split("/resolve/")
        blob = self.files[urllib.parse.unquote(rest.split("/", 1)[1])]
        start, _, end = headers.get("Range", "bytes=0-").split("=")[1].partition("-")
        if not self.ranges:
            return Response(blob.read(0, blob.size))
        stop = int(end) + 1 if end else blob.size
        return Response(blob.read(int(start), stop), 206 if headers.get("Range") else 200)

    def fetched(self):
        """Paths of the file requests, in order."""
        return [
            urllib.parse.unquote(u.rsplit("/", 1)[1]) for u, _ in self.requests if "/resolve/" in u
        ]


def model_header(ggml_type: int) -> bytes:
    """A qwen3-shaped model whose weights are one big tensor of ggml_type."""
    entries = [
        meta("general.architecture", "qwen3"),
        meta("qwen3.block_count", 1),
        meta("qwen3.embedding_length", 4096),
        meta("qwen3.feed_forward_length", 11008),
        meta("qwen3.attention.head_count", 32),
        meta("qwen3.attention.head_count_kv", 8),
    ]
    tensors = [
        tensor("token_embd.weight", (4096, 1024), Q8_0),
        tensor("output.weight", (4096, 1024), Q8_0),
        tensor("blk.0.ffn_up.weight", (4096, 262144), ggml_type),
    ]
    return gguf_bytes(entries, tensors, data=False)


def virtual_model(ggml_type: int) -> Blob:
    header = model_header(ggml_type)
    info = read_gguf(io.BytesIO(header))
    return Blob(header, info.data_offset + sum(t.n_bytes for t in info.tensors) + 4096)


def fit_of(blob: Blob, ctx: int = 4096):
    return estimate(model_shape(read_gguf(io.BytesIO(blob.prefix))), ctx)


def small_model() -> Blob:
    entries = [meta("general.architecture", "qwen3"), meta("qwen3.block_count", 1)]
    entries += [meta("qwen3.embedding_length", 64), meta("qwen3.attention.head_count", 4)]
    return Blob.real(gguf_bytes(entries, [tensor("blk.0.attn_q.weight", (64, 64), F16)]))


QUANTS = {
    "Model-F32.gguf": virtual_model(F32),
    "Model-F16.gguf": virtual_model(F16),
    "Model-Q8_0.gguf": virtual_model(Q8_0),
    "mmproj-Model-f16.gguf": Blob(b"x", 10),  # smaller, but never a suggestion
    "Model-Q2-00001-of-00002.gguf": Blob(b"x", 20),
}


def client_for(hub: FakeHub, token=None) -> HubClient:
    return HubClient(token=token, opener=hub)


# --- the Hub client ------------------------------------------------------------


def test_repo_keeps_lfs_gguf_files_pinned_to_the_commit():
    hub = FakeHub(QUANTS)
    repo = client_for(hub).repo(REPO)
    assert repo.commit == COMMIT and repo.license == "apache-2.0" and repo.gated is False
    assert [f.path for f in repo.files] == sorted(QUANTS)  # not README.md or non-LFS raw.gguf
    assert repo.file("Model-F16.gguf").sha256 == QUANTS["Model-F16.gguf"].sha256
    assert "?blobs=true" in hub.requests[0][0] and "/revision/main" in hub.requests[0][0]
    assert repo.file("mmproj-Model-f16.gguf").is_projector
    assert repo.file("Model-Q2-00001-of-00002.gguf").is_split
    url = client_for(hub).file_url(repo, repo.file("Model-F16.gguf"))
    assert url == f"https://huggingface.co/{REPO}/resolve/{COMMIT}/Model-F16.gguf"
    with pytest.raises(HubNotFound):
        repo.file("missing.gguf")


@pytest.mark.parametrize(
    "fields, licence",
    [
        ({"cardData": {"license": "other", "license_name": "gemma"}}, "gemma"),
        ({"cardData": {}, "tags": ["gguf", "license:mit"]}, "mit"),
        ({"cardData": {"license": ["mit", "apache-2.0"]}}, "mit, apache-2.0"),
        ({"cardData": None}, hf_hub.UNKNOWN_LICENSE),
    ],
)
def test_licence(fields, licence):
    assert client_for(FakeHub(**fields)).repo(REPO).license == licence


@pytest.mark.parametrize("bad", ["no-slash", "a/b/c", "../x", "org/..", "org/x?y=1", "org/x#f"])
def test_repo_id_is_validated_before_any_request(bad):
    hub = FakeHub()
    with pytest.raises(ValueError):
        client_for(hub).repo(bad)
    assert hub.requests == []


def test_search_asks_for_gguf_by_downloads_and_caps_the_limit():
    hub = FakeHub()
    hub.search_results = [
        {"id": "a/b-GGUF", "downloads": 5, "likes": 1, "tags": ["license:mit"]},
        {"id": "not a repo id", "downloads": 9},
    ]
    found = client_for(hub).search("qwen", limit=500)
    assert [(m.repo_id, m.license) for m in found] == [("a/b-GGUF", "mit")]
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(hub.requests[0][0]).query)
    assert query["filter"] == ["gguf"] and query["limit"] == ["100"]
    assert query["sort"] == ["downloads"] and query["search"] == ["qwen"]


def test_token_goes_to_the_hub_only_and_is_never_shown():
    hub = FakeHub(QUANTS)
    client = HubClient.from_env({"HF_TOKEN": "hf_secret"}, opener=hub)
    client.repo(REPO)
    client._open(f"https://cdn.example/{REPO}/resolve/{COMMIT}/Model-Q8_0.gguf")
    assert hub.requests[0][1]["Authorization"] == "Bearer hf_secret"
    assert "Authorization" not in hub.requests[1][1]
    assert client.has_token and "hf_secret" not in repr(client)
    assert not HubClient.from_env({}).has_token


def test_a_redirect_to_another_host_drops_the_token_but_keeps_the_range():
    request = urllib.request.Request("https://huggingface.co/o/r/resolve/c/f.gguf")
    request.add_header("Authorization", "Bearer hf_secret")
    request.add_header("Range", "bytes=10-")
    handler = hf_hub._DropAuthOnRedirect()
    cdn = handler.redirect_request(request, None, 302, "Found", {}, "https://cdn.hf.co/x?sig=1")
    same = handler.redirect_request(request, None, 307, "Moved", {}, "https://huggingface.co/n")
    assert not cdn.has_header("Authorization") and cdn.get_header("Range") == "bytes=10-"
    assert same.get_header("Authorization") == "Bearer hf_secret"


@pytest.mark.parametrize(
    "status, code, error, gated",
    [
        (401, "GatedRepo", HubAccessDenied, True),
        (403, "", HubAccessDenied, False),
        (404, "EntryNotFound", HubNotFound, None),
        (500, "", HubError, None),
    ],
)
def test_http_errors(status, code, error, gated):
    hub = FakeHub()
    hub.errors["/api/models/"] = (status, code)
    with pytest.raises(error) as raised:
        client_for(hub).repo(REPO)
    if gated is not None:
        assert raised.value.gated is gated


def test_a_network_failure_is_a_hub_error():
    class Down:
        def open(self, request, timeout=None):
            raise urllib.error.URLError("no route")

    with pytest.raises(HubError, match="no route"):
        HubClient(opener=Down()).repo(REPO)


def test_read_header_grows_the_prefix_and_never_fetches_the_weights(monkeypatch):
    monkeypatch.setattr(hf_hub, "FIRST_HEADER_FETCH", 64)
    hub = FakeHub(QUANTS)
    client = client_for(hub)
    repo = client.repo(REPO)
    info = client.read_header(repo, repo.file("Model-F16.gguf"))
    assert info.architecture == "qwen3" and len(info.tensors) == 3
    ranges = [h["Range"] for u, h in hub.requests if "/resolve/" in u]
    assert ranges[:3] == ["bytes=0-63", "bytes=64-127", "bytes=128-255"]  # only the new bytes
    last_end = int(ranges[-1].rsplit("-", 1)[1])
    assert last_end < 2 * info.header_bytes < QUANTS["Model-F16.gguf"].size // 1000


def test_read_header_refuses_a_server_that_ignores_ranges(monkeypatch):
    monkeypatch.setattr(hf_hub, "FIRST_HEADER_FETCH", 64)
    hub = FakeHub({"small.gguf": small_model()}, ranges=False)
    client = client_for(hub)
    repo = client.repo(REPO)
    with pytest.raises(HubError, match="ignored the byte range"):
        client.read_header(repo, repo.file("small.gguf"))


def test_read_header_of_something_else_is_a_gguf_error():
    hub = FakeHub({"fake.gguf": Blob(b"not a gguf file at all" * 10)})
    client = client_for(hub)
    repo = client.repo(REPO)
    with pytest.raises(GgufError):
        client.read_header(repo, repo.file("fake.gguf"))


# --- preview ---------------------------------------------------------------------


def _preview(hub, path, budget_mb, ctx=4096):
    client = client_for(hub)
    return acq.preview(client, client.repo(REPO), path, ctx, budget_mb)


def test_preview_estimates_from_the_header_alone():
    hub = FakeHub(QUANTS)
    budget = reservation_mb(fit_of(QUANTS["Model-Q8_0.gguf"]).high_mb)
    checked = _preview(hub, "Model-Q8_0.gguf", budget)
    assert checked.verdict == VERDICT_CLEARLY_FITS and checked.suggestion is None
    assert checked.estimate == fit_of(QUANTS["Model-Q8_0.gguf"])
    assert checked.commit == COMMIT and checked.to_dict()["file"]["path"] == "Model-Q8_0.gguf"
    assert hub.fetched() == ["Model-Q8_0.gguf"]


def test_a_too_big_file_suggests_the_largest_that_clearly_fits_without_fetching_hopeless_ones():
    budget = reservation_mb(fit_of(QUANTS["Model-Q8_0.gguf"]).high_mb)
    assert classify(fit_of(QUANTS["Model-F16.gguf"]), budget) == VERDICT_CLEARLY_TOO_BIG
    hub = FakeHub(QUANTS)
    checked = _preview(hub, "Model-F32.gguf", budget)
    assert checked.verdict == VERDICT_CLEARLY_TOO_BIG
    assert checked.suggestion.path == "Model-Q8_0.gguf"
    assert checked.suggestion_estimate == fit_of(QUANTS["Model-Q8_0.gguf"])
    assert hub.fetched() == ["Model-F32.gguf", "Model-Q8_0.gguf"]  # F16 skipped unfetched


def test_a_clear_fit_is_suggested_before_a_larger_borderline_one():
    f16 = fit_of(QUANTS["Model-F16.gguf"])
    budget = (f16.low_mb + reservation_mb(f16.high_mb)) / 2
    assert classify(f16, budget) == VERDICT_BORDERLINE
    checked = _preview(FakeHub(QUANTS), "Model-F32.gguf", budget)
    assert checked.suggestion.path == "Model-Q8_0.gguf"
    without_q8 = {k: v for k, v in QUANTS.items() if k != "Model-Q8_0.gguf"}
    checked = _preview(FakeHub(without_q8), "Model-F32.gguf", budget)
    assert checked.suggestion.path == "Model-F16.gguf"  # borderline beats nothing


def test_no_suggestion_when_nothing_smaller_could_fit():
    hub = FakeHub(QUANTS)
    checked = _preview(hub, "Model-F32.gguf", budget_mb=500)
    assert checked.verdict == VERDICT_CLEARLY_TOO_BIG and checked.suggestion is None
    assert hub.fetched() == ["Model-F32.gguf"]


@pytest.mark.parametrize("path", ["mmproj-Model-f16.gguf", "Model-Q2-00001-of-00002.gguf"])
def test_projectors_and_split_parts_are_refused(path):
    with pytest.raises(acq.AcquireRefused):
        _preview(FakeHub(QUANTS), path, 10_000)


# --- acquire ---------------------------------------------------------------------


def _ready(files=None, token=None, **repo_fields):
    files = files or {"small.gguf": small_model()}
    hub = FakeHub(files, **repo_fields)
    client = client_for(hub, token)
    repo = client.repo(REPO)
    checked = acq.preview(client, repo, next(iter(files)), 4096, 10_000)
    hub.requests.clear()
    return hub, client, repo, checked


def _acquire(client, repo, checked, cache, licence="apache-2.0", **kwargs):
    kwargs.setdefault("disk_free", lambda p: 1 << 40)
    return acq.acquire(client, repo, checked, cache, licence, **kwargs)


def test_acquire_downloads_verifies_records_and_reuses(tmp_path):
    hub, client, repo, checked = _ready()
    path = _acquire(client, repo, checked, tmp_path)
    blob = checked.file
    assert path == tmp_path / "blobs" / f"{blob.sha256}.gguf"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == blob.sha256
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert record == {
        "repo_id": REPO,
        "commit": COMMIT,
        "path": "small.gguf",
        "size": blob.size,
        "sha256": blob.sha256,
        "license": "apache-2.0",
    }
    assert acq.cached_model(tmp_path, blob) == path
    hub.requests.clear()
    assert _acquire(client, repo, checked, tmp_path) == path and hub.requests == []


def test_acquire_resumes_a_partial_download(tmp_path):
    hub, client, repo, checked = _ready()
    data = hub.files["small.gguf"].prefix
    part = acq.blob_path(tmp_path, checked.file.sha256)
    part.parent.mkdir(parents=True)
    part.with_name(part.name + ".part").write_bytes(data[:100])
    path = _acquire(client, repo, checked, tmp_path)
    assert path.read_bytes() == data
    assert [h.get("Range") for _, h in hub.requests] == ["bytes=100-"]


def test_a_hash_mismatch_fails_and_keeps_nothing(tmp_path):
    good = small_model()
    hub, client, repo, checked = _ready({"small.gguf": Blob(good.prefix, sha256="0" * 64)})
    with pytest.raises(acq.AcquireFailed, match="SHA-256"):
        _acquire(client, repo, checked, tmp_path)
    assert list((tmp_path / "blobs").iterdir()) == []


def test_a_file_that_matches_its_hash_but_isnt_gguf_is_removed(tmp_path):
    hub, client, repo, checked = _ready()
    bad = Blob.real(b"GGUF" + b"\xff" * 64)
    hub.files["small.gguf"] = bad
    checked = acq.FitPreview(**{**checked.__dict__, "file": HubFile("small.gguf", 68, bad.sha256)})
    with pytest.raises(acq.AcquireFailed, match="isn't usable GGUF"):
        _acquire(client, repo, checked, tmp_path)
    assert list((tmp_path / "blobs").iterdir()) == []


@pytest.mark.parametrize(
    "change, message",
    [
        ({"licence": "mit"}, "licence"),
        ({"licence": None}, "licence"),
        ({"quota_bytes": 100}, "quota"),
        ({"disk_free": lambda p: 10}, "GB free"),
    ],
)
def test_refusals_come_before_any_download(tmp_path, change, message):
    hub, client, repo, checked = _ready()
    with pytest.raises(acq.AcquireRefused, match=message):
        _acquire(client, repo, checked, tmp_path, **change)
    assert hub.requests == []


def test_a_too_big_preview_or_another_commit_is_refused(tmp_path):
    hub, client, repo, checked = _ready()
    too_big = acq.FitPreview(**{**checked.__dict__, "verdict": VERDICT_CLEARLY_TOO_BIG})
    with pytest.raises(acq.AcquireRefused, match="budget"):
        _acquire(client, repo, too_big, tmp_path)
    moved = acq.FitPreview(**{**checked.__dict__, "commit": "b" * 40})
    with pytest.raises(acq.AcquireRefused, match="another repository or commit"):
        _acquire(client, repo, moved, tmp_path)
    assert hub.requests == []


def test_a_gated_repository_needs_a_token_with_access(tmp_path):
    hub, client, repo, checked = _ready(gated="manual")
    with pytest.raises(acq.AcquireRefused, match="HF_TOKEN"):
        _acquire(client, repo, checked, tmp_path)
    assert hub.requests == []
    hub, client, repo, checked = _ready(token="hf_x", gated="manual")
    hub.errors["/resolve/"] = (403, "GatedRepo")
    with pytest.raises(acq.AcquireRefused, match="no access"):
        _acquire(client, repo, checked, tmp_path)


def test_the_quota_counts_what_the_cache_already_holds(tmp_path):
    hub, client, repo, checked = _ready()
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "other.gguf").write_bytes(b"\0" * 1000)
    size = checked.file.size
    with pytest.raises(acq.AcquireRefused, match="quota"):
        _acquire(client, repo, checked, tmp_path, quota_bytes=size + 999)
    assert _acquire(client, repo, checked, tmp_path, quota_bytes=size + 1000).is_file()
