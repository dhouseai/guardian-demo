# component: shared_mimo_hub
# role: hugging_face_hub_client
# consumes: guardian/shared/model_fit/gguf_metadata.py, the Hugging Face Hub HTTP API
# produces: HubClient, HubModel, HubRepo, HubFile, HubError, HubAccessDenied, HubNotFound
# db_role: none

"""The Hugging Face Hub, as the fit check needs it
(HERA-024-SUB-5-BUG-1-SUB-7; decision D12, v1 source).

- search(): GGUF repositories matching a query, most downloaded first.
- repo(): one repository at one commit: its GGUF files with their size and
  SHA-256 (the LFS pointer's, so nothing is hashed locally before the
  download), the licence, and whether it's gated or private.
- read_header(): a GGUF file's header through HTTP byte ranges, growing the
  prefix until gguf_metadata can parse it, so a model is estimated before
  any multi-GB download.
- file_url() and open_file(): a file pinned to the repository's commit, in
  the (url, offset) form llama_cpp_install.download() resumes with.

The token (HF_TOKEN) stays on the server. It's sent to the Hub's own host
only: a redirect to another host (the CDN's signed URL) drops it.
"""

import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple, Union

from guardian.shared.model_fit.gguf_metadata import (
    MAX_HEADER_BYTES,
    GgufError,
    GgufModelInfo,
    GgufTruncated,
    read_gguf,
)

ENDPOINT = "https://huggingface.co"
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
FIRST_HEADER_FETCH = 8 * 1024 * 1024  # a Qwen3 header (151k-token vocabulary) is about 6 MB
MAX_JSON_BYTES = 32 * 1024 * 1024
TIMEOUT_S = 60
MAX_SEARCH_RESULTS = 100
UNKNOWN_LICENSE = "unknown"
_REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SPLIT = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


class HubError(RuntimeError):
    """The Hub couldn't be reached, or answered with something unusable."""


class HubAccessDenied(HubError):
    """401 or 403: a gated or private repository without a token that has
    access. The Hub also answers 401 for a repository that doesn't exist."""

    def __init__(self, message: str, gated: bool = False):
        super().__init__(message)
        self.gated = gated


class HubNotFound(HubError):
    """404: no such file or revision."""


@dataclass(frozen=True)
class HubFile:
    path: str
    size: int
    sha256: str

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def is_split(self) -> bool:
        """One part of a split model (...-00001-of-00003.gguf)."""
        return bool(_SPLIT.search(self.path))

    @property
    def is_projector(self) -> bool:
        """A multimodal projector, loaded beside a model, not a model."""
        return self.name.lower().startswith("mmproj")


@dataclass(frozen=True)
class HubModel:
    """One search result."""

    repo_id: str
    downloads: int
    likes: int
    license: str


@dataclass(frozen=True)
class HubRepo:
    repo_id: str
    commit: str  # every file URL is pinned to it
    gated: Union[bool, str]  # False, "auto" or "manual"
    private: bool
    license: str  # UNKNOWN_LICENSE when the model card names none
    license_link: Optional[str]
    files: Tuple[HubFile, ...]  # the GGUF files, by path

    def file(self, path: str) -> HubFile:
        found = next((f for f in self.files if f.path == path), None)
        if found is None:
            raise HubNotFound(f"{self.repo_id} has no GGUF file {path!r}")
        return found


def _license(card: Mapping[str, Any], tags) -> str:
    value = card.get("license")
    if value == "other" and card.get("license_name"):
        value = card["license_name"]
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value)
    if not value:
        value = next((t[8:] for t in tags or () if str(t).startswith("license:")), None)
    return str(value) if value else UNKNOWN_LICENSE


def _gguf_file(sibling: Mapping[str, Any]) -> Optional[HubFile]:
    """A sibling that is a GGUF file with a usable LFS size and SHA-256, else None."""
    path, lfs = sibling.get("rfilename"), sibling.get("lfs") or {}
    if not isinstance(path, str) or not path.lower().endswith(".gguf"):
        return None
    size, sha256 = lfs.get("size"), lfs.get("sha256")
    if not isinstance(size, int) or size <= 0 or not _SHA256.fullmatch(str(sha256)):
        return None  # not stored in LFS: no SHA-256 to verify against
    return HubFile(path, size, sha256)


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Keeps Range across a redirect, but not Authorization to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        old_host = urllib.parse.urlsplit(req.full_url).netloc
        if new is not None and urllib.parse.urlsplit(new.full_url).netloc != old_host:
            new.remove_header("Authorization")
        return new


def _hub_error(exc: urllib.error.HTTPError, url: str) -> HubError:
    headers = exc.headers or {}
    code = headers.get("X-Error-Code", "")
    message = f"{url}: HTTP {exc.code} {headers.get('X-Error-Message') or exc.reason}"
    exc.close()
    if exc.code in (401, 403):
        return HubAccessDenied(message, gated=code == "GatedRepo")
    if exc.code == 404:
        return HubNotFound(message)
    return HubError(message)


class HubClient:
    """opener is injectable for tests; it needs open(request, timeout=...)."""

    def __init__(
        self,
        token: Optional[str] = None,
        endpoint: str = ENDPOINT,
        opener=None,
        timeout: float = TIMEOUT_S,
    ):
        self._token = token or None
        self.endpoint = endpoint.rstrip("/")
        self._host = urllib.parse.urlsplit(self.endpoint).netloc
        self._opener = opener or urllib.request.build_opener(_DropAuthOnRedirect)
        self._timeout = timeout

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ, **kwargs) -> "HubClient":
        token = next((environ[v] for v in TOKEN_VARIABLES if environ.get(v)), None)
        return cls(token=token, **kwargs)

    @property
    def has_token(self) -> bool:
        return self._token is not None

    def __repr__(self) -> str:  # never the token itself
        return f"HubClient({self.endpoint!r}, token={'set' if self._token else 'none'})"

    def _open(self, url: str, headers: Optional[Mapping[str, str]] = None):
        request = urllib.request.Request(url, headers={"User-Agent": "hera-model-fit"})
        for key, value in (headers or {}).items():
            request.add_header(key, value)
        if self._token and urllib.parse.urlsplit(url).netloc == self._host:
            request.add_header("Authorization", f"Bearer {self._token}")
        try:
            return self._opener.open(request, timeout=self._timeout)
        except urllib.error.HTTPError as exc:
            raise _hub_error(exc, url) from exc
        except OSError as exc:  # URLError, timeouts, resets
            raise HubError(f"{url}: {exc}") from exc

    def _get_json(self, path: str, query: Optional[Mapping[str, str]] = None) -> Any:
        url = self.endpoint + path + ("?" + urllib.parse.urlencode(query) if query else "")
        try:
            with self._open(url) as response:
                body = response.read(MAX_JSON_BYTES + 1)
        except OSError as exc:  # a reset while reading
            raise HubError(f"{url}: {exc}") from exc
        if len(body) > MAX_JSON_BYTES:
            raise HubError(f"{url}: the answer is larger than {MAX_JSON_BYTES} bytes")
        try:
            return json.loads(body)
        except ValueError as exc:
            raise HubError(f"{url}: the answer isn't JSON") from exc

    def search(self, query: str, limit: int = 20) -> Tuple[HubModel, ...]:
        """GGUF repositories matching query, most downloaded first."""
        limit = max(1, min(int(limit), MAX_SEARCH_RESULTS))
        query_string = {"search": query, "filter": "gguf", "sort": "downloads"}
        query_string.update({"direction": "-1", "limit": str(limit)})
        found = self._get_json("/api/models", query_string)
        if not isinstance(found, list):
            raise HubError("the search answer isn't a list")
        return tuple(
            HubModel(
                repo_id=str(m.get("id")),
                downloads=int(m.get("downloads") or 0),
                likes=int(m.get("likes") or 0),
                license=_license({}, m.get("tags")),
            )
            for m in found
            if isinstance(m, dict) and _REPO_ID.fullmatch(str(m.get("id")))
        )

    def repo(self, repo_id: str, revision: str = "main") -> HubRepo:
        """repo_id at revision (a branch, tag or commit), resolved to its commit."""
        if not _REPO_ID.fullmatch(repo_id) or repo_id.split("/")[1] in (".", ".."):
            raise ValueError(f"not a repository id: {repo_id!r}")
        rev = urllib.parse.quote(revision, safe="")
        data = self._get_json(f"/api/models/{repo_id}/revision/{rev}", {"blobs": "true"})
        if not isinstance(data, dict) or not _COMMIT.fullmatch(str(data.get("sha"))):
            raise HubError(f"{repo_id}: the answer has no commit")
        card = data.get("cardData") or {}
        siblings = data.get("siblings") or []
        files = (_gguf_file(s) for s in siblings if isinstance(s, dict))
        return HubRepo(
            repo_id=repo_id,
            commit=data["sha"],
            gated=data.get("gated") or False,
            private=bool(data.get("private")),
            license=_license(card, data.get("tags")),
            license_link=card.get("license_link"),
            files=tuple(sorted((f for f in files if f), key=lambda f: f.path)),
        )

    def file_url(self, repo: HubRepo, file: HubFile) -> str:
        path = urllib.parse.quote(file.path)
        return f"{self.endpoint}/{repo.repo_id}/resolve/{repo.commit}/{path}"

    def open_file(self, url: str, offset: int = 0):
        """A response from offset on; llama_cpp_install.download()'s open_url."""
        return self._open(url, {"Range": f"bytes={offset}-"} if offset else None)

    def read_range(self, url: str, start: int, length: int) -> bytes:
        """Up to length bytes from start; fewer only at the end of the file."""
        with self._open(url, {"Range": f"bytes={start}-{start + length - 1}"}) as response:
            if start and response.status != 206:
                raise HubError(f"{url}: the server ignored the byte range")
            chunks, got = [], 0
            while got < length:  # a 200 from byte 0 is read only as far as needed
                chunk = response.read(length - got)
                if not chunk:
                    break
                chunks.append(chunk)
                got += len(chunk)
            return b"".join(chunks)

    def read_header(
        self, repo: HubRepo, file: HubFile, max_header_bytes: int = MAX_HEADER_BYTES
    ) -> GgufModelInfo:
        """file's parsed GGUF header, fetched as a growing byte-range prefix."""
        url = self.file_url(repo, file)
        limit = min(max_header_bytes, file.size)
        want = min(FIRST_HEADER_FETCH, limit)
        prefix = b""
        while True:
            prefix += self.read_range(url, len(prefix), want - len(prefix))
            if len(prefix) < want:
                raise GgufError(f"{file.path}: got {len(prefix)} bytes, asked for {want}")
            try:
                return read_gguf(io.BytesIO(prefix), max_header_bytes, file_size=file.size)
            except GgufTruncated:
                if want >= limit:
                    raise
                want = min(want * 2, limit)
