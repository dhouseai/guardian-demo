# component: playground
# role: playground_local_server
# consumes: playground/fetch_runtime.py, playground/build.py, requirements-acs.txt
# produces: the playground's site, built into a temporary folder and served on 127.0.0.1
# db_role: none

"""Build the playground's page and serve it on this machine (D-5b, R-73). Standard
library only.

    python -I playground/serve_local.py [--port 8000] [--runtime DIR]

1. Fetches the Pyodide runtime and the two PyPI wheels with `fetch_runtime.py`, each
   hash-checked, into a cache folder outside the repository (a per-user folder unless
   `--runtime` names another). A second run finds them there and downloads nothing.
2. Builds the site with `build.py` into a new temporary folder. `build.py` reads the
   committed files, so the tree must be clean: an edited or untracked file stops the
   build with its own message, and nothing is served.
3. Serves that folder on 127.0.0.1 only, with the MIME types set here rather than
   taken from the system (on Windows, `http.server` reads them from the registry).
4. On Ctrl+C, stops and deletes the temporary site. The cache folder is kept."""

import argparse
import functools
import http.server
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":  # python -I puts neither this folder nor the cwd on sys.path
    sys.path.append(str(ROOT))
from playground import build, fetch_runtime, runtime  # noqa: E402

HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".json": "application/json",
    ".zip": "application/zip",
    ".whl": "application/zip",
    ".txt": "text/plain; charset=utf-8",
}


def default_runtime() -> Path:
    """A per-user cache folder, outside any checkout."""
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        base = Path(os.environ["LOCALAPPDATA"])
    elif os.environ.get("XDG_CACHE_HOME"):
        base = Path(os.environ["XDG_CACHE_HOME"])
    else:
        base = Path.home() / ".cache"
    return base / "guardian-demo" / f"pyodide-{runtime.VERSION}"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **MIME}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # each run is a fresh build
        super().end_headers()


class Server(http.server.ThreadingHTTPServer):
    """A port another run holds is refused, not shared: HTTPServer sets SO_REUSEADDR,
    which on Windows lets a second socket bind an address already in use."""
    allow_reuse_address = os.name != "nt"


def make_server(site: Path, port: int) -> Server:
    handler = functools.partial(Handler, directory=str(site))
    return Server((HOST, port), handler)


def port_number(text: str) -> int:
    port = int(text)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"{port} isn't a port (0 to 65535)")
    return port


def prepare(runtime_dir: Path) -> tuple:
    """(temporary folder, site folder inside it): fetched, checked and built."""
    reqs = (ROOT / "requirements-acs.txt").read_text(encoding="utf-8")
    done = fetch_runtime.fetch(runtime_dir, reqs)
    kept = sum(state == "kept" for state in done.values())
    print(f"runtime: {runtime_dir} ({len(done) - kept} fetched, {kept} kept)", flush=True)
    temp = Path(tempfile.mkdtemp(prefix="guardian-demo-site-"))
    try:
        build.build(ROOT, runtime_dir, [runtime_dir], temp / "site")
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return temp, temp / "site"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the playground and serve it on "
                                                 f"{HOST}.")
    parser.add_argument("--port", type=port_number, default=DEFAULT_PORT,
                        help=f"the port on {HOST} (default {DEFAULT_PORT})")
    parser.add_argument("--runtime", type=Path, default=None,
                        help="the download cache, outside the repository "
                             "(default: a per-user cache folder)")
    args = parser.parse_args(argv)
    runtime_dir = args.runtime or default_runtime()
    try:
        temp, site = prepare(runtime_dir)
    except runtime.BuildError as exc:
        print(f"SERVE STOPPED: {exc}", file=sys.stderr)
        return 1
    except build.STOPS as exc:  # URLError is an OSError
        print(f"SERVE STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    try:
        try:
            server = make_server(site, args.port)
        except OSError as exc:
            print(f"SERVE STOPPED: can't listen on {HOST}:{args.port} ({exc}); "
                  "try another --port", file=sys.stderr)
            return 1
        with server:
            print(f"Serving the playground at http://{HOST}:{server.server_address[1]}/ "
                  "(Ctrl+C stops it)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("stopped", flush=True)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
