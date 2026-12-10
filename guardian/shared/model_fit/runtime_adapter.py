# component: shared_mimo_hub
# role: llama_server_runtime_adapter
# consumes: llama-server (llama.cpp), guardian/shared/model_host/errors.py,
#           guardian/shared/model_reservations.py, guardian/shared/model_fit/fit_estimate.py
# produces: LaunchConfig, LlamaServerAdapter, LlamaServerProcess, llama_server_command,
#           get_json, safe_file_name
# db_role: none

"""Starts and stops llama-server processes (HERA-024-SUB-5-BUG-1-SUB-2, the part
HERA-024-SUB-6B's model host needs; D13: llama.cpp everywhere).

The command line is fixed per configuration, with the flags the SUB-4 spike
found necessary:
- --fit off, always. The default --fit on silently shrinks the context or
  moves layers to the CPU, so HERA's measured reservation would no longer
  describe what's running.
- -ngl 999 -np 1 -fa on, -c and -ctk/-ctv as measured, and --alias with the
  model key, so a request's "model" is the reservation table's key.

start() waits for /health, then checks through /props that the server
really got the context it was given. The process runs on its own; this
module never touches CUDA.

The binary is configured by path. Choosing and downloading the pinned build
per OS and GPU is llama_cpp_build.py and llama_cpp_install.py.
"""

import dataclasses
import json
import logging
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from guardian.shared.model_fit.fit_estimate import MODES
from guardian.shared.model_host.errors import ModelLoadFailed, ProcessNotStopped
from guardian.shared.model_reservations import KV_CACHE_TYPES

logger = logging.getLogger(__name__)

READY_TIMEOUT_S = 300.0
STOP_TIMEOUT_S = 30.0
POLL_INTERVAL_S = 0.25
LOG_TAIL_BYTES = 4000


@dataclass(frozen=True)
class LaunchConfig:
    model_key: str
    gguf_path: Path
    context_length: int
    kv_cache_type: str
    mode: str  # gen | embed | rerank
    port: int
    host: str = "127.0.0.1"
    verbose: bool = False  # -lv 4: the buffer sizes a fit-check measurement reads

    def __post_init__(self):
        if self.kv_cache_type not in KV_CACHE_TYPES:
            raise ValueError(f"kv_cache_type must be one of {sorted(KV_CACHE_TYPES)}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        if not 0 < self.port < 65536 or self.context_length < 1:
            raise ValueError("port and context_length must be positive (port < 65536)")


def llama_server_command(binary: Path, cfg: LaunchConfig) -> List[str]:
    kv = cfg.kv_cache_type
    command = [
        str(binary),
        "-m", str(cfg.gguf_path),
        "-c", str(cfg.context_length),
        "-ngl", "999",
        "--fit", "off",
        "-fa", "on",
        "-ctk", kv,
        "-ctv", kv,
        "-np", "1",
        "--alias", cfg.model_key,
        "--host", cfg.host,
        "--port", str(cfg.port),
        "--no-webui",
    ]  # fmt: skip
    if cfg.mode == "embed":
        command += ["--embedding", "--pooling", "last"]
    elif cfg.mode == "rerank":
        command += ["--reranking"]
    if cfg.verbose:  # b11228 logs its buffer sizes and offload only at verbosity 4
        command += ["-lv", "4"]
    return command


def safe_file_name(model_key: str) -> str:
    """A model key as a file name (log and PID files), e.g. ornith-1.0-9b_q6_k."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model_key)


def get_json(url: str, timeout: float = 2.0) -> tuple:
    """(status, parsed body or None). Connection errors give (0, None)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, OSError, ValueError):
        return 0, None


class LlamaServerProcess:
    def __init__(
        self,
        popen: subprocess.Popen,
        cfg: LaunchConfig,
        log_path: Path,
        binary: Optional[Path] = None,
    ):
        self._popen = popen
        self.cfg = cfg
        self.log_path = log_path
        self.binary = binary  # what it was launched from (P4-S6: its image is measured)

    @property
    def pid(self) -> int:
        return self._popen.pid

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg.host}:{self.cfg.port}"

    def poll(self) -> Optional[int]:
        """The exit code, or None while running."""
        return self._popen.poll()

    def stop(self, timeout_s: float = STOP_TIMEOUT_S) -> None:
        if self._popen.poll() is None:
            self._popen.terminate()
            try:
                self._popen.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self._popen.kill()
                self._popen.wait(timeout=timeout_s)

    def log_tail(self) -> str:
        try:
            data = self.log_path.read_bytes()[-LOG_TAIL_BYTES:]
        except OSError:
            return ""
        return data.decode("utf-8", errors="replace")


class LlamaServerAdapter:
    name = "llama-server"

    def __init__(
        self,
        binary: Path,
        log_dir: Path,
        ready_timeout_s: float = READY_TIMEOUT_S,
        get_json: Callable[[str], tuple] = get_json,
        popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    ):
        self.binary = Path(binary).resolve()
        self.log_dir = Path(log_dir).resolve()
        self.ready_timeout_s = ready_timeout_s
        self._get_json = get_json
        self._popen = popen

    def version(self) -> str:
        """The build tag ("b11228") from `llama-server --version`."""
        result = subprocess.run(
            [str(self.binary), "--version"], capture_output=True, text=True, timeout=30
        )
        # "version: 0.5.0-dev (build 11228, commit …)"; older builds print
        # "version: 11228 (4364bf723)".
        output = result.stdout + result.stderr
        match = re.search(r"\bbuild (\d+)", output) or re.search(r"version:\s*(\d+) \(", output)
        if not match:
            raise ModelLoadFailed(f"can't read the llama-server version from {self.binary}")
        return f"b{match.group(1)}"

    def command(self, cfg: LaunchConfig) -> List[str]:
        return llama_server_command(self.binary, cfg)

    def start(
        self, cfg: LaunchConfig, on_spawn: Optional[Callable[[int], None]] = None
    ) -> LlamaServerProcess:
        """Launches the server and waits until it's ready with the requested
        context. on_spawn(pid) runs as soon as the process exists, before the
        (possibly minutes-long) wait, so a caller can record it. ModelLoadFailed
        (after stopping the process) otherwise; if on_spawn raises, the process
        is stopped and its error propagates. If the process can't be stopped
        after a failure, ProcessNotStopped carries it (it may hold VRAM)."""
        # The server runs in the binary's folder, so its paths must be absolute.
        cfg = dataclasses.replace(cfg, gguf_path=Path(cfg.gguf_path).resolve())
        if not cfg.gguf_path.is_file():
            raise ModelLoadFailed(f"{cfg.model_key}: model file not found: {cfg.gguf_path}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{safe_file_name(cfg.model_key)}.log"
        try:
            with log_path.open("wb") as log:
                popen = self._popen(
                    self.command(cfg),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=str(self.binary.parent),
                )
        except OSError as exc:  # a missing or unrunnable binary
            raise ModelLoadFailed(f"{cfg.model_key}: can't start {self.binary}: {exc}") from exc
        process = LlamaServerProcess(popen, cfg, log_path, self.binary)
        try:
            if on_spawn is not None:
                on_spawn(process.pid)
            self._wait_ready(process)
        except BaseException as exc:
            try:
                process.stop()
            except Exception as stop_exc:
                raise ProcessNotStopped(
                    f"{cfg.model_key}: the load failed ({exc}) and the process couldn't be "
                    f"stopped ({stop_exc})",
                    process,
                ) from exc
            raise
        return process

    def _wait_ready(self, process: LlamaServerProcess) -> None:
        deadline = time.monotonic() + self.ready_timeout_s
        while True:
            code = process.poll()
            if code is not None:
                raise ModelLoadFailed(
                    f"{process.cfg.model_key}: llama-server exited with {code} while "
                    f"loading:\n{process.log_tail()}"
                )
            status, _ = self._get_json(f"{process.base_url}/health")
            if status == 200:
                break
            if time.monotonic() >= deadline:
                raise ModelLoadFailed(
                    f"{process.cfg.model_key}: not ready after {self.ready_timeout_s:g}s"
                )
            time.sleep(POLL_INTERVAL_S)
        _, props = self._get_json(f"{process.base_url}/props")
        n_ctx = None
        if isinstance(props, dict):
            settings = props.get("default_generation_settings")
            n_ctx = (settings or {}).get("n_ctx", props.get("n_ctx"))
        if n_ctx is None:
            logger.warning("%s: /props didn't report n_ctx", process.cfg.model_key)
        elif n_ctx != process.cfg.context_length:
            raise ModelLoadFailed(
                f"{process.cfg.model_key}: llama-server runs with n_ctx={n_ctx}, not the "
                f"measured {process.cfg.context_length}"
            )
