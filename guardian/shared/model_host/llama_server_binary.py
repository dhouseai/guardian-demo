# component: shared_mimo_hub
# role: model_host_llama_server_resolution
# consumes: guardian/shared/model_fit/llama_cpp_build.py,
#           guardian/shared/model_fit/llama_cpp_install.py
# produces: installed_llama_server
# db_role: none

"""Where "llama_server": "auto" in the host configuration points.

"auto" takes the pinned build that llama_cpp_install put on this machine
(HERA-024-SUB-5-BUG-1-SUB-2): the build for this OS and driver, under
"llama_cpp_root" or the installer's default folder. The host never
downloads it; if it isn't installed, loading the config fails with the
install command.
"""

from pathlib import Path
from typing import Optional


def installed_llama_server(root: Optional[Path] = None) -> Path:
    """llama-server from the pinned build installed for this machine, or
    ValueError naming the install command. Never downloads."""
    from guardian.shared.model_fit.llama_cpp_build import BuildUnavailable, build_for_this_machine
    from guardian.shared.model_fit.llama_cpp_install import default_root, installed_binary

    try:
        build = build_for_this_machine()
    except BuildUnavailable as exc:
        raise ValueError(
            f'"llama_server": "auto": no prebuilt llama.cpp for this machine ({exc}); '
            "give the binary's path instead"
        ) from exc
    folder = Path(root) if root is not None else default_root()
    binary = installed_binary(folder, build)
    if binary is None:
        option = f" --root {folder}" if root is not None else ""
        raise ValueError(
            f'"llama_server": "auto": llama.cpp {build.build} ({build.flavour}) isn\'t '
            f"installed under {folder}; install it with "
            f"`python -m guardian.shared.model_fit.llama_cpp_install{option}`"
        )
    return binary
