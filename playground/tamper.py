# component: playground
# role: playground_scene_2_tamper
# consumes: guardian/browser (build_browser_guardian, run_sequence),
#           guardian/acs_guardian (chain_verify, store_reader, store_layout)
# produces: run_tamper, edit_stored_entry, verify_copy, TAMPER_TEXT, CASES
# db_role: sqlite_wal_append_only (a fresh store per run; its copies edited through sqlite3)

"""Scene 2 (D-4c): someone who can write the store's file edits a stored record.

**A run** plays scene 1 in a fresh browser Guardian and store, then closes the
store: closing the last connection checkpoints the WAL into the main file, so
a copy made after it misses no entry. It copies the store folder once per case
and, on each copy but the first, makes one edit through its own `sqlite3`
connection, as someone holding the file would. It drops the
`entries_no_update` trigger, then changes the denied step's `request_hash`
inside `entry_json` (case `request`) or its `decision` column (case
`decision`). The edit never goes through `ChainStore` and never sees the
Guardian.

**Each copy is verified** with `verify_session_chain` through a read-only
`StoreReader`, which is what `verify-chain` runs, and, if that passes, against
the chain heads the agent received in its signed replies
(`check_published_heads`, what `verify-chain --heads` adds).

**The decision isn't chained.** This Guardian keeps a step's decision only in
the `decision` column beside the chained entry; ACS v0.1's ContextEntry has no
member for it. So case `decision` passes both checks: the documented limit,
which the page states (D-3c report §7).

Every store and copy lives in one temporary folder, deleted when the run ends;
in the browser that is Pyodide's in-memory file system, so nothing outlives the
run. Errors are shown, never thrown, as in scenes.py."""

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from guardian.acs_guardian.chain_verify import check_published_heads, verify_session_chain
from guardian.acs_guardian.store_layout import tenant_file_name
from guardian.acs_guardian.store_reader import StoreReader
from guardian.browser import build_browser_guardian, run_sequence

CASES = ("unedited", "request", "decision")
_DENIED = "SELECT seq, entry_json, entry_hash, decision FROM entries WHERE session_id = ?" \
          " AND decision = 'deny' ORDER BY seq LIMIT 1"

TAMPER_TEXT = {
    "scene_2_title": "Scene 2: someone with the store's file edits the record",
    "scene_2_story": (
        "The Guardian records each step of a session in an append-only store: a database "
        "trigger refuses any change to a stored entry. Someone who can write the file can "
        "drop that trigger. This scene runs scene 1 again in a fresh store, closes it, and "
        "makes three copies. It edits two of them directly, then checks each copy with "
        "the same verification that the verify-chain command runs."),
    "scene_2_button": "Run scene 2",
    "scene_2_unedited_label": "Copy 1: not edited",
    "scene_2_unedited_says": "The untouched copy verifies: every entry is there and the "
                             "chain recomputes to the stored head.",
    "scene_2_request_label": "Copy 2: what the denied step asked for is changed",
    "scene_2_request_says": "Changing what was asked breaks the chain: the entry's hash no "
                            "longer matches its content.",
    "scene_2_decision_label": "Copy 3: the denied step's stored decision is changed",
    "scene_2_decision_says": (
        "Changing the stored decision from deny to allow is not caught. This Guardian "
        "doesn't put the decision in the chained entry (ACS v0.1's entry has no member for "
        "it), so the chain commits to what was asked, not to what was decided. The signed "
        "replies the agent kept show the real decision, but only to someone who holds "
        "their HMAC key."),
    "scene_2_chain": (
        "What the chain can and can't show: its hashes are plain SHA-256, so someone who "
        "can write the file can also rewrite every later entry to match an edit, and the "
        "first check would pass. Checking against the chain heads the agent received with "
        "each signed reply catches that. Those replies are signed with a shared HMAC key, "
        "so they are evidence only to someone who holds that key, not to an outsider."),
}


def edit_stored_entry(db_path: Path, session_id: str, case: str) -> dict:
    """The edit, on a copy's file through its own connection: drop the update
    trigger, then change the session's first denied entry. Takes a path, never
    the Guardian or its store."""
    connection = sqlite3.connect(db_path, isolation_level=None)
    try:
        found = connection.execute(_DENIED, (session_id,)).fetchone()
        if found is None:
            raise ValueError("the session has no denied step to edit")
        seq, entry_json, entry_hash, decision = found
        connection.execute("DROP TRIGGER entries_no_update")
        where = (session_id, seq)
        if case == "request":
            entry = json.loads(entry_json)
            old = entry["request_hash"]
            entry["request_hash"] = new = old[:-1] + ("1" if old.endswith("0") else "0")
            connection.execute("UPDATE entries SET entry_json = ? WHERE session_id = ? AND"
                               " seq = ?", (json.dumps(entry, sort_keys=True,
                                                       separators=(",", ":")), *where))
            column = "request_hash, inside the entry"
        elif case == "decision":
            old, new, column = decision, "allow", "the decision column beside the entry"
            connection.execute("UPDATE entries SET decision = ? WHERE session_id = ? AND"
                               " seq = ?", (new, *where))
        else:
            raise ValueError(f"unknown edit {case!r}")
        return {"entry_hash": entry_hash, "column": column, "old": old, "new": new}
    finally:
        connection.close()


def verify_copy(store_dir: Path, tenant_id: str, session_id: str, heads: list) -> dict:
    reader = StoreReader(store_dir)
    try:
        result = verify_session_chain(reader, tenant_id, session_id)
    finally:
        reader.close()
    shown = {"ok": result["ok"], "reason": result.get("reason"),
             "entries": result.get("entries")}
    if result["ok"]:
        shown["heads"] = check_published_heads(result["hashes"], heads)
    return shown


def run_tamper(policy: dict, scene: dict, *, store_root=None) -> dict:
    """Scene 2 on `scene` (scene 1's sequence); never raises."""
    folder = None
    try:
        folder = Path(tempfile.mkdtemp(prefix="guardian-tamper-", dir=store_root))
        return _tamper(policy, scene, folder)
    except Exception as exc:  # noqa: BLE001 - shown as an error, never as a result
        return {"ok": False, "kind": "run", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)


def _tamper(policy: dict, scene: dict, folder: Path) -> dict:
    live = folder / "live"
    guardian = build_browser_guardian(policy, store_dir=live)
    try:
        run = run_sequence(guardian, scene)
    finally:
        guardian.store.close()  # checkpoints the WAL: the copies miss nothing
    tenant_id, session_id = scene["tenant_id"], run["session_id"]
    heads = [r["chain_hash"] for r in run["results"] if r.get("chain_hash")]
    rows = {r.get("chain_hash"): (number, r["method"])
            for number, r in enumerate(run["results"], start=1)}
    copied = sorted(path.name for path in live.iterdir())
    cases = []
    for case in CASES:
        copy = folder / case
        shutil.copytree(live, copy)
        change = None
        if case != "unedited":
            change = edit_stored_entry(copy / tenant_file_name(tenant_id), session_id, case)
            change["row"], change["method"] = rows[change.pop("entry_hash")]
        cases.append({"case": case, "change": change,
                      "check": verify_copy(copy, tenant_id, session_id, heads)})
    return {"ok": True, "copied_files": copied, "cases": cases}
