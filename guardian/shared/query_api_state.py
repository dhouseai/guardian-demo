# component: shared_mimo_hub
# role: query_api_workspace_state_persistence
# consumes: memory/long_term/state.json
# produces: load_state, save_state, check_state_accessible, truncate_query
# db_role: file_backed_json_read_write

"""query_api Workspace State Persistence (HERA-REM-002-SUB-3).

Extracted out of guardian/query_api/service.py for Law #1.1 headroom — pure
state-file I/O with no FastAPI routing of its own, the canonical
"algorithmic logic lives in guardian/shared/" case service.py's endpoints
(health_check, ingest) now delegate to.

STATE_FILE/TEMP_STATE_FILE are read at CALL TIME from THIS module's own
globals, not guardian.query_api.service's, because every function below is
DEFINED here. A test that needs to isolate these functions from the
real memory/long_term/state.json must patch
guardian.shared.query_api_state.STATE_FILE/.TEMP_STATE_FILE directly — a
patch on a service.py re-export of the same name would only rebind
service.py's own copy of that name and never reach the lookup these
functions actually perform: Python module attributes are independent
copies made at import time, not linked references back to this module.

save_state() raises the same fastapi.HTTPException it always has —
importing HTTPException here is a minor layering exception to every
other guardian/shared/ module's HTTP-agnosticism, kept deliberately to avoid
changing this write-path's externally-visible error contract during a
pure extraction.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

from fastapi import HTTPException

logger = logging.getLogger("query_api")

BASE_DIR = Path(__file__).resolve().parents[2]
STATE_FILE = BASE_DIR / "memory" / "long_term" / "state.json"
TEMP_STATE_FILE = STATE_FILE.with_suffix(".json.tmp")
MAX_QUERY_LENGTH = int(os.getenv("MAX_QUERY_LENGTH", "4000"))


def _empty_state() -> Dict[str, Any]:
    """A fresh empty-state dict every call — never a shared mutable
    literal. Returning the same dict/list objects on every fallback (as
    a module-level constant would) lets one caller's in-place mutation
    (e.g. execution_traces.append(...)) permanently corrupt every future
    fallback for the rest of the process."""
    return {
        "component_states": {},
        "current_task_id": "",
        "active_session_metadata": {},
        "execution_traces": [],
    }


def load_state() -> Dict[str, Any]:
    """Load state from JSON file with resilience fallback."""
    try:
        if not STATE_FILE.exists():
            logger.critical("State file not found: %s", STATE_FILE)
            _init_fallback_state()
            return _load_state_from_file()
        with open(STATE_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError as e:
                logger.critical("State file corruption detected: %s", str(e))
                _init_fallback_state()
                return _load_state_from_file()
    except OSError as e:
        logger.critical("Failed to read state file: %s", str(e))
        _init_fallback_state()
        return _load_state_from_file()


def _init_fallback_state() -> None:
    """Initialize database with fallback schema structure."""
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump(_empty_state(), f, indent=2)
    except OSError:
        pass


def _load_state_from_file() -> Dict[str, Any]:
    """Load state from file after fallback initialization."""
    if STATE_FILE.exists():
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return _empty_state()


def save_state(state: Dict[str, Any]) -> None:
    """Save state to JSON file using POSIX atomic write with rollback."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = TEMP_STATE_FILE
    try:
        with open(tmp_path, "w") as f:
            json.dump(state, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(STATE_FILE))
    except Exception as e:
        logger.error("Transaction rollback failed: %s", str(e))
        if tmp_path.exists():
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise HTTPException(status_code=500, detail="State write transaction aborted") from e


def check_state_accessible() -> bool:
    """True iff the state file exists (creating a fallback if missing)
    and parses as JSON — the exact check guardian.query_api.service's
    /health endpoint reports as healthy/unhealthy."""
    try:
        if not STATE_FILE.exists():
            _init_fallback_state()
        with open(STATE_FILE, "r") as f:
            json.load(f)
        return True
    except Exception:
        return False


def truncate_query(query: str, max_length: int = MAX_QUERY_LENGTH) -> str:
    """Truncate query to max_length if it exceeds the limit."""
    if len(query) > max_length:
        logger.warning("L_obs truncated from %d to %d characters", len(query), max_length)
        return query[:max_length]
    return query
