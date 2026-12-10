# component: shared_mimo_hub
# role: model_host_configuration
# consumes: guardian/shared/model_reservations.py, guardian/shared/model_host/lineage.py,
#           guardian/shared/model_host/llama_server_binary.py,
#           guardian/shared/model_host/role_bindings.py
# produces: HostedModel, HostConfig, load_host_config
# db_role: none

"""The model host's configuration (HERA-024-SUB-6B).

A JSON file names which models this GPU machine serves, on which local
ports, and where the llama-server binary and model files are. Everything
that determines VRAM (context length, KV type, mode, reservation and tier
declaration) comes from the model's row in model_reservations, never from the
file, so a host can't serve a configuration other than the measured one.

    {
      "llama_server": "C:/hera/llama.cpp/b11228/llama-server.exe",
      "models_dir": "C:/Users/me/.lmstudio/models",
      "state_dir": "C:/hera/model_host",
      "listen": {"host": "127.0.0.1", "port": 8090},
      "idle_ttl_s": 600,
      "models": [
        {"model_key": "ornith-1.0-9b@q6_k", "port": 8101},
        {"model_key": "qwen3-14b@q4_k_s", "port": 8102, "idle_ttl_s": 300}
      ]
    }

A model's file defaults to models_dir / its table row's gguf_file
(publisher/repository/file.gguf); "gguf_path" overrides it. Relative paths
resolve against the config file's directory.

A model with no table row (HERA-024-SUB-5-BUG-1 D14) names its file by SHA-256
and gives its configuration; the fit registry decides its reservation when
the host starts (its server half), and without a result there it isn't
served. Its file defaults to the model cache (model_fit/model_acquire):

    {"model_key": "qwen3-14b-ud-q3_k_xl", "port": 8105, "gguf_sha256": "<64 hex>",
     "context_length": 8192, "kv_cache_type": "q8_0", "mode": "gen"}

"tier" is optional there and is only a declaration (Phase 3 Q2): the host
decides each model's effective tier when it resolves it (effective_tier,
in its server half): exclusive at 14B parameters and up, or when declared
exclusive; "shared" on a model of 14B and up is refused. A table row's
declaration comes from its role (the teacher rows declare exclusive). A
table row's SHA-256 comes from the catalogue, so a registry result measured
on this machine takes precedence over the table.

"gguf_sha256" is the model's weights_sha256, its identity (Q3/D-10, identity.py;
model_key is only a label): mandatory, and a table row's must be the catalogue's.

"derived_from" is optional (D-11, lineage.py): the source the model declares
it was derived from, {"provider": ..., "artifact": ..., "revision": <full commit>}.
A declaration beside identity, never in it, and never inferred; serving doesn't
need one, but without it no adapter or FFT output is compatible with the model.

"roles" is optional (S5, role_bindings.py): {"worker": "<model_key>"} binds the
live role to a configured gen model; without it the worker is the measured worker row.

"llama_server": "auto" takes the pinned build installed on this machine
(llama_server_binary.py); the host never downloads it.
"""

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, Optional

from guardian.shared.hardware_scheduler import SUPPORTED_TIERS
from guardian.shared.model_fit.fit_estimate import MODES
from guardian.shared.model_host.identity import ModelIdentity, ServingConfig, normalize_sha256
from guardian.shared.model_host.lineage import (
    SourceRef,
    check_declarations,
    declared_source,
    optional_source_ref,
)
from guardian.shared.model_host.llama_server_binary import installed_llama_server
from guardian.shared.model_host.role_bindings import DEFAULT_ROLE_BINDINGS, parse_role_bindings
from guardian.shared.model_reservations import KV_CACHE_TYPES, reservation_for

AUTO = "auto"
SOURCE_TABLE = "table"
SOURCE_REGISTRY = "registry"
SOURCE_ESTIMATE = "estimate"  # an estimated registry result, served until measured
SOURCE_UNRESOLVED = "unresolved"
DEFAULT_IDLE_TTL_S = 600  # R2: 10 minutes
DEFAULT_LISTEN_PORT = 8090
MODE_BY_ROLE = {"embedder": "embed", "reranker": "rerank"}


@dataclass(frozen=True)
class HostedModel:
    model_key: str
    gguf_path: Path
    port: int
    idle_ttl_s: float
    context_length: int
    kv_cache_type: str
    mode: str
    reservation_mb: Optional[int]  # None until the fit registry resolves it
    # The effective tier once MachineView.resolve() has decided it (Q2). Before
    # that, the table row's tier, which only a host with no MachineView uses.
    tier: Optional[str]
    gguf_sha256: str  # the declared weights_sha256 (Q3/D-10), and the fit registry's key
    source: str = "table"  # SOURCE_TABLE, SOURCE_REGISTRY, SOURCE_ESTIMATE or SOURCE_UNRESOLVED
    declared_tier: Optional[str] = None  # Q2: the entry's or row's declaration; it can only raise
    derived_from: Optional[SourceRef] = None  # D-11: declared source, not identity

    def __post_init__(self):
        sha = normalize_sha256(self.gguf_sha256, f"{self.model_key}: gguf_sha256")
        object.__setattr__(self, "gguf_sha256", sha)
        optional_source_ref(self.derived_from, f"{self.model_key}: derived_from")

    @property
    def weights_sha256(self) -> str:
        """The model's identity; gguf_sha256 under its Q3/D-10 name."""
        return self.gguf_sha256

    @property
    def identity(self) -> ModelIdentity:
        """What the model is: its weights only, never its key, path or tier."""
        return ModelIdentity(self.gguf_sha256)

    @property
    def serving(self) -> ServingConfig:
        """How it's served: not part of its identity."""
        return ServingConfig(self.context_length, self.kv_cache_type, self.mode)

    def same_deployment(self, other: "HostedModel") -> bool:
        """The same model (identity) served the same way, whatever the keys."""
        return (self.identity, self.serving) == (other.identity, other.serving)


@dataclass(frozen=True)
class HostConfig:
    llama_server: Path
    state_dir: Path
    listen_host: str
    listen_port: int
    models: Mapping[str, HostedModel]
    roles: Mapping[str, str] = DEFAULT_ROLE_BINDINGS  # S5: live role -> model_key


def _port(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 65536:
        raise ValueError(f"{what} must be a port number, got {value!r}")
    return value


def _ttl(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{what} must be a positive number of seconds, got {value!r}")
    return float(value)


def _table_sha256(entry: dict, gguf_file: str, key: str) -> str:
    """A table row's weights_sha256 (Q3/D-10): the catalogue's for its file. A
    configured one that differs is refused: the row was measured on that file."""
    catalogued = catalogue_sha256(gguf_file)
    if "gguf_sha256" not in entry:
        if catalogued is None:
            raise ValueError(
                f"{key}: the catalogue has no SHA-256 for {gguf_file}; give gguf_sha256"
            )
        return catalogued
    configured = normalize_sha256(entry["gguf_sha256"], f"{key}: gguf_sha256")
    if catalogued is not None and configured != catalogued:
        raise ValueError(
            f"{key}: gguf_sha256 {configured[:12]} isn't the catalogue's {catalogued[:12]}"
        )
    return configured


def _registry_model(entry: dict, key: str, base: Path) -> dict:
    """The settings of a model with no table row (D14): the fit registry
    decides its reservation when the host starts."""
    sha = normalize_sha256(entry.get("gguf_sha256"), f"{key}: gguf_sha256")
    ctx = entry.get("context_length")
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 1:
        raise ValueError(f"{key}: context_length must be a positive int, got {ctx!r}")
    kv, mode, tier = entry.get("kv_cache_type"), entry.get("mode", "gen"), entry.get("tier")
    if kv not in KV_CACHE_TYPES or mode not in MODES or tier not in (None, *SUPPORTED_TIERS):
        raise ValueError(f"{key}: invalid kv_cache_type {kv!r}, mode {mode!r} or tier {tier!r}")
    raw_path = entry.get("gguf_path")
    if raw_path:
        path = base / raw_path
    else:
        from guardian.shared.model_fit.model_acquire import blob_path, default_cache

        path = blob_path(default_cache(), sha)  # where SUB-7's acquisition put it
    return dict(
        gguf_path=path.resolve(),
        context_length=ctx,
        kv_cache_type=kv,
        mode=mode,
        reservation_mb=None,
        tier=tier,
        gguf_sha256=sha,
        source=SOURCE_UNRESOLVED,
        declared_tier=tier,
    )


def hosted_model(entry: dict, models_dir: Path, default_ttl_s: float, base: Path) -> HostedModel:
    key = entry.get("model_key")
    if not isinstance(key, str) or not key:
        raise ValueError(f"model_key must be a non-empty string, got {key!r}")
    if "weights_sha256" in entry:  # one spelling, so two hashes can't disagree
        raise ValueError(f"{key}: give the weights' SHA-256 as gguf_sha256, not weights_sha256")
    try:
        row = reservation_for(key)
    except KeyError:
        if "gguf_sha256" not in entry:
            raise ValueError(
                f"{key!r} has no measured reservation and names no gguf_sha256; it can't be hosted"
            ) from None
        settings = _registry_model(entry, key, base)
    else:
        raw_path = entry.get("gguf_path")
        settings = dict(
            gguf_path=(base / raw_path if raw_path else models_dir / row.gguf_file).resolve(),
            context_length=row.context_length,
            kv_cache_type=row.kv_cache_type,
            mode=MODE_BY_ROLE.get(row.role, "gen"),
            reservation_mb=row.reservation_mb,
            tier=row.tier,
            gguf_sha256=_table_sha256(entry, row.gguf_file, key),
            source=SOURCE_TABLE,
            declared_tier=row.declared_tier,
        )
    return HostedModel(
        model_key=key,
        port=_port(entry.get("port"), f"{key}: port"),
        idle_ttl_s=_ttl(entry.get("idle_ttl_s", default_ttl_s), f"{key}: idle_ttl_s"),
        derived_from=declared_source(entry, key),
        **settings,
    )


@functools.lru_cache(maxsize=None)
def catalogue_sha256(gguf_file: str) -> Optional[str]:
    """The SHA-256 the catalogue records for a table row's file, if any: the
    fit registry's key for that model (D14)."""
    from guardian.shared.model_fit.catalogue import load_catalogue

    found = next((m for m in load_catalogue().models.values() if m.gguf_file == gguf_file), None)
    return None if found is None else found.sha256


def parse_host_config(
    raw: dict,
    base: Path,
    find_llama_server: Callable[[Optional[Path]], Path] = installed_llama_server,
) -> HostConfig:
    """Every path in the result is absolute: llama-server runs in its
    binary's folder, so a relative model path would resolve there instead.
    find_llama_server resolves "auto" (injectable for tests)."""
    base = Path(base).resolve()
    for key in ("llama_server", "state_dir", "models"):
        if key not in raw:
            raise ValueError(f"model host config: {key} is required")
    listen = raw.get("listen", {})
    listen_port = _port(listen.get("port", DEFAULT_LISTEN_PORT), "listen.port")
    default_ttl = _ttl(raw.get("idle_ttl_s", DEFAULT_IDLE_TTL_S), "idle_ttl_s")
    models_dir = base / raw.get("models_dir", ".")
    models = [hosted_model(m, models_dir, default_ttl, base) for m in raw["models"]]
    if not models:
        raise ValueError("model host config: models is empty")
    keys = [m.model_key for m in models]
    ports = [m.port for m in models] + [listen_port]
    if len(set(keys)) != len(keys) or len(set(ports)) != len(ports):
        raise ValueError("model host config: model keys and ports must be unique")
    check_declarations(models)  # D-11: one declaration per set of weights
    if raw["llama_server"] == AUTO:
        root = raw.get("llama_cpp_root")
        llama_server = find_llama_server((base / root).resolve() if root else None)
    else:
        llama_server = (base / raw["llama_server"]).resolve()
    return HostConfig(
        llama_server=llama_server,
        state_dir=(base / raw["state_dir"]).resolve(),
        listen_host=listen.get("host", "127.0.0.1"),
        listen_port=listen_port,
        models=MappingProxyType({m.model_key: m for m in models}),
        roles=parse_role_bindings(raw.get("roles"), models),
    )


def load_host_config(path) -> HostConfig:
    path = Path(path)
    return parse_host_config(json.loads(path.read_text(encoding="utf-8")), path.parent)
