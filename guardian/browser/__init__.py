# component: browser
# role: browser_mode_package
# consumes: guardian/browser (keyring, sequence)
# produces: DemoKeyring, build_browser_guardian, run_sequence
# db_role: none

"""The Guardian's browser mode (D-3b): the same Guardian as server mode, built
from a policy document and a keyring held in memory, with a scripted agent
that runs a step sequence through it in process. No HTTP server, no trace
thread, no signals, no keyring or policy file. Its own import contract keeps
it off the server, the process entry point and the HERA client."""

from guardian.browser.keyring import DemoKeyring
from guardian.browser.sequence import build_browser_guardian, run_sequence

__all__ = ["DemoKeyring", "build_browser_guardian", "run_sequence"]
