# component: constants
# role: shared_physical_law_constants
# consumes: none
# produces: L_OBS_MAX_CHARS, ID_SEGMENT_REGEX, TENANT_ID_PATTERN, SESSION_ID_PATTERN,
#           WINDOWS_RESERVED_NAMES, LOCAL_GPU_RESOURCE_NAME
# db_role: none

"""Shared constants for Milestone 7 System Identity Law compliance.

Centralized so a change to a hard bound (e.g. Law #7's L_obs=4000) happens
in one place instead of drifting across independently-defined
module-level constants in atdp_logger.py, llm_client.py, and
search_tools.py.

TENANT_ID_PATTERN and SESSION_ID_PATTERN (HERA-023-SUB-0) guard IDs that
become path segments of
memory/long_term/tenants/{tenant_id}/atdp_trajectories/{session_id}.json:
no separators, dots or empty names, so an ID can never leave its directory.
They live here, in a module that imports nothing of the package's, so
atdp_logger and the ATDP readers can all use them without an import cycle.
"""

import re

L_OBS_MAX_CHARS = 4000

# The single physical GPU every VRAM lock protects (the laptop RTX 5070 Ti).
# Lives here, not in llm_client (which re-exports it), so hardware_scheduler
# can use it while llm_client imports hardware_scheduler (HERA-024-SUB-5).
LOCAL_GPU_RESOURCE_NAME = "rtx5070ti_gpu0"

# One rule for both IDs; error messages quote it rather than restating it.
ID_SEGMENT_REGEX = r"[A-Za-z0-9_-]{1,64}"
TENANT_ID_PATTERN = re.compile(f"^{ID_SEGMENT_REGEX}$")
SESSION_ID_PATTERN = TENANT_ID_PATTERN

# Device names Windows refuses as a file or directory name, with or without
# an extension ("NUL", "nul.json"), whatever the case. The repo is
# bind-mounted from a Windows host in development, so an ID that is one of
# these can't be a path segment even though it matches the pattern.
WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
