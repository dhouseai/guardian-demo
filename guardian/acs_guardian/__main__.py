# component: acs_guardian
# role: acs_guardian_process_entry_point
# consumes: guardian/acs_guardian (assembly, server, chain_verify, agbom, store_reader),
#           guardian/acs_guardian/bundle.py
# produces: main
# db_role: sqlite_wal_append_only (through ChainStore)

"""The Guardian as a separate host process (AD-1; R-1: in query_api's network
namespace, on the MVP path the same WSL2 distribution; not a compose service).

    python -m guardian.acs_guardian serve --store DIR --keyring FILE --trace FILE
        [--port 8095] [--host 127.0.0.1] [--timeout-ms N]
        [--allowed-model DIGEST ...] [--banned-model DIGEST ...] | [--policy FILE]
        [--keyring-group GROUP] [--tenant-id-pattern REGEX] [--forbidden-dir DIR ...]
    python -m guardian.acs_guardian agbom --store DIR --tenant T --session S [--format F]
    python -m guardian.acs_guardian verify-chain --store DIR --tenant T --session S [--heads FILE]

`--tenant-id-pattern` (every command; D-1b) replaces HERA's tenant id form,
`[A-Za-z0-9_-]{1,64}`, matched whole and ASCII-only; store.py's fixed
tenant id check applies whatever it allows. `serve --forbidden-dir` adds a
directory the keyring, store, policy file and trace must not be in, on top
of the repository, never instead of it.

`serve` refuses to start (exit 2, one reason on stderr, no fallback) for a
host other than 127.0.0.1, a keyring that is missing, unreadable, too open,
inside the repository or without an active key, a store directory or trace
file inside the repository, a relative trace path, a store from before the
hex file names, or store files that name no accepted tenant.
It terminates the sessions a previous Guardian left open, then prints one
readiness line and serves until SIGINT/SIGTERM. ACS-Trace is applicable, so
`--trace` is required.

Q10 (the Guardian as its own OS user, guardian-acs, which an installer outside
this repository creates): `--policy FILE` reads the model lists
from a root-owned file, every folder above it protected (policy_file.py), instead of
the command line, and can't be combined with `--allowed-model`/`--banned-model`. `--keyring-group`
lets the keyring be read, never written, by that group: query_api's user
reads it there (keyring.py).

`agbom` serialises a session's stored canonical AgBOM (ACS-Inspect 2, on
request) as `cyclonedx-1.6` (default) or `canonical`. `verify-chain`
recomputes a session's chain and, with `--heads` (one chain_hash per line,
e.g. from HERA's audit record), checks every published head is in it, in
order. Both print JSON and never print keys or request content. Both open
the store read-only (note 7, D-3c: store_reader.py) and create nothing: a
path that isn't a store, a store without its `store-layout` file or a
tenant with no file in it exits 2."""

import argparse
import json
import re
import signal
import sys
import threading
from pathlib import Path

from guardian.acs_guardian.agbom import to_cyclonedx
from guardian.acs_guardian.assembly import DeploymentConfig, build_guardian
from guardian.acs_guardian.bundle import POLICY_VERSION, BundleConfig
from guardian.acs_guardian.chain_verify import check_published_heads, verify_session_chain
from guardian.acs_guardian.policy_file import digest_set, load_policy_file
from guardian.acs_guardian.server import PATH, make_server
from guardian.acs_guardian.store import TENANT_ID, StoreError
from guardian.acs_guardian.store_reader import StoreReader
from guardian.shared.acs.keyring import REPO_ROOT, KeyringError

DEFAULT_TIMEOUT_MS = 2000  # frozen from the WSL2 measurement (acs_client/config.py)


def _pattern(text: str) -> re.Pattern:
    try:
        return re.compile(text, re.ASCII)
    except re.error as exc:
        raise argparse.ArgumentTypeError(f"not a regular expression: {exc}") from None


def _forbidden(args) -> tuple:
    return (REPO_ROOT, *(path.resolve() for path in args.forbidden_dir))


def _bundle(args) -> BundleConfig:
    if args.policy is not None:
        if args.allowed_model or args.banned_model:
            raise ValueError("--policy can't be combined with --allowed-model or --banned-model")
        return load_policy_file(args.policy, forbidden_dirs=_forbidden(args))
    return BundleConfig(banned_model_digests=digest_set(args.banned_model, "--banned-model"),
                        allowed_model_digests=(digest_set(args.allowed_model, "--allowed-model")
                                               if args.allowed_model else None))


def _serve(args) -> int:
    deployment = DeploymentConfig(
        store_dir=args.store, keyring_path=args.keyring, trace_path=args.trace,
        timeout_default_ms=args.timeout_ms, port=args.port, host=args.host,
        bundle=_bundle(args), keyring_group=args.keyring_group,
        tenant_id_pattern=args.tenant_id_pattern, forbidden_dirs=_forbidden(args))
    guardian = build_guardian(deployment)
    server = make_server(guardian.core, port=deployment.port,
                         max_body=deployment.max_request_bytes,
                         requests_per_second=deployment.requests_per_second)
    stop = threading.Event()

    def _stop(*_):
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    print(json.dumps({"ready": f"http://127.0.0.1:{server.server_address[1]}{PATH}",
                      "terminated_at_start": guardian.terminated_at_start}), flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        if hasattr(guardian.trace, "flush"):
            guardian.trace.flush()
        guardian.store.close()
    return 0


def _agbom(args) -> int:
    store = StoreReader(args.store, tenant_id_pattern=args.tenant_id_pattern)
    try:
        session = store.session(args.tenant, args.session)
    finally:
        store.close()
    if session is None or session["agbom"] is None:
        print(json.dumps({"error": "no AgBOM for that session"}))
        return 1
    document = session["agbom"]
    if args.format == "cyclonedx-1.6":
        document = to_cyclonedx(document, generator_version=POLICY_VERSION)
    print(json.dumps(document, indent=1, sort_keys=True))
    return 0


def _verify(args) -> int:
    store = StoreReader(args.store, tenant_id_pattern=args.tenant_id_pattern)
    try:
        result = verify_session_chain(store, args.tenant, args.session)
    finally:
        store.close()
    if result["ok"] and args.heads:
        heads = [line.strip() for line in args.heads.read_text("utf-8").splitlines()
                 if line.strip()]
        result["published"] = check_published_heads(result["hashes"], heads)
        result["ok"] = result["published"]["ok"]
    result.pop("hashes", None)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m guardian.acs_guardian")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--store", type=Path, required=True)
    serve.add_argument("--keyring", type=Path, required=True)
    serve.add_argument("--trace", type=Path, required=True)
    serve.add_argument("--port", type=int, default=8095)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS)
    serve.add_argument("--allowed-model", action="append", default=[])
    serve.add_argument("--banned-model", action="append", default=[])
    serve.add_argument("--policy", type=Path)
    serve.add_argument("--keyring-group")
    serve.add_argument("--forbidden-dir", type=Path, action="append", default=[])
    for name in ("agbom", "verify-chain"):
        sub = commands.add_parser(name)
        sub.add_argument("--store", type=Path, required=True)
        sub.add_argument("--tenant", required=True)
        sub.add_argument("--session", required=True)
    for sub in commands.choices.values():
        sub.add_argument("--tenant-id-pattern", type=_pattern, default=TENANT_ID)
    commands.choices["agbom"].add_argument("--format", default="cyclonedx-1.6",
                                           choices=("cyclonedx-1.6", "canonical"))
    commands.choices["verify-chain"].add_argument("--heads", type=Path)
    args = parser.parse_args(argv)
    try:
        return {"serve": _serve, "agbom": _agbom, "verify-chain": _verify}[args.command](args)
    except (KeyringError, StoreError, ValueError, OSError) as exc:
        print(f"acs_guardian: refusing to {args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
