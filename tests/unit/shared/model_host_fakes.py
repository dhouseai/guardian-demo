# component: m24_test_suite
# role: model_host_test_doubles
# consumes: guardian/shared/model_host/config.py
# produces: FakeRuntime, FakeProcess, FakeClock, FakeVerifier, host_config
# db_role: none

"""Test doubles for the model host (HERA-024-SUB-6B): a runtime that starts
no real process, a weight verifier that reads no file, and a controllable
clock."""

import threading
from pathlib import Path

from guardian.shared.model_host.config import parse_host_config
from guardian.shared.model_host.errors import ModelLoadFailed, ProcessNotStopped
from guardian.shared.model_host.weights import WeightsCheck

WORKER = "ornith-1.0-9b@q6_k"
TEACHER = "qwen3-14b@q4_k_s"
EMBEDDER = "text-embedding-qwen3-embedding-0.6b"
RERANKER = "qwen3-reranker-0.6b"
PORTS = {WORKER: 8101, TEACHER: 8102, EMBEDDER: 8103, RERANKER: 8104}


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeProcess:
    _next_pid = 40000

    def __init__(self, cfg):
        FakeProcess._next_pid += 1
        self.pid = FakeProcess._next_pid
        self.cfg = cfg
        self.exit_code = None
        self.stopped = False
        self.stop_failures = 0  # how many stop() calls raise before one succeeds

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.cfg.port}"

    def poll(self):
        return self.exit_code

    def stop(self, timeout_s: float = 30.0) -> None:
        if self.stop_failures:
            self.stop_failures -= 1
            raise OSError("simulated: the process won't die")
        self.stopped = True
        if self.exit_code is None:
            self.exit_code = 0

    def crash(self, code: int = 1) -> None:
        self.exit_code = code


class FakeVerifier:
    """WeightsVerifier's interface (Phase 3 Q4) for tests whose GGUF paths
    don't exist: every model passes as declared, and verified records the
    keys in order. S6's own tests use the real verifier on real files."""

    def __init__(self):
        self.verified = []

    def verify(self, model):
        self.verified.append(model.model_key)
        return WeightsCheck(model.identity, Path(model.gguf_path), 0, 0)


class FakeRuntime:
    """The adapter interface (start(LaunchConfig, on_spawn) -> process), in the
    real adapter's order: spawn, on_spawn(pid), then wait for readiness.
    fail_next makes the next readiness wait fail (the process is stopped and
    ModelLoadFailed raised); gate, when set, holds the wait until released."""

    def __init__(self):
        self.started = []  # every FakeProcess that became ready, in order
        self.spawned = []  # every FakeProcess spawned, ready or not
        self.fail_next = False
        self.gate = None
        self._lock = threading.Lock()

    def start(self, cfg, on_spawn=None):
        process = FakeProcess(cfg)
        self.spawned.append(process)
        try:
            if on_spawn is not None:
                on_spawn(process.pid)
            if self.gate is not None:
                self.gate.wait(5)
            with self._lock:
                if self.fail_next:
                    self.fail_next = False
                    raise ModelLoadFailed(f"{cfg.model_key}: simulated failure")
                self.started.append(process)
        except BaseException as exc:
            try:
                process.stop()
            except Exception as stop_exc:  # as the real adapter does
                raise ProcessNotStopped(f"{cfg.model_key}: {stop_exc}", process) from exc
            raise
        return process

    def running(self):
        return [p.cfg.model_key for p in self.started if p.poll() is None]


def host_config(tmp_path: Path, models=(WORKER, TEACHER, EMBEDDER, RERANKER), ttl=600):
    raw = {
        "llama_server": "bin/llama-server",
        "models_dir": "models",
        "state_dir": "state",
        "listen": {"host": "127.0.0.1", "port": 8090},
        "idle_ttl_s": ttl,
        "models": [{"model_key": key, "port": PORTS[key]} for key in models],
    }
    return parse_host_config(raw, tmp_path)
