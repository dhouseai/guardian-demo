# Guardian demo

A guardian that checks each step an AI agent takes against a policy before it runs. It signs each reply with HMAC and keeps a hash-chained record of the session.

**Try it in your browser:** <https://dhouseai.github.io/guardian-demo/> (everything runs in the tab).

![Scene 1 on the playground: the steered send_email is denied under control-argument-trust](docs/scene-1.png)

## Limits, first

- **HMAC, not public-key signatures.** The Guardian's replies, which carry the record's chain heads, are signed with HMAC-SHA256 under a shared key. Anyone holding the key can forge a reply, and a third party can't verify one offline. The record itself is a plain SHA-256 chain: someone who can write its file can rewrite the whole chain, and only the heads in the signed replies show it.
- **The stored decision isn't chained.** The chain commits to what each step asked for, not to the decision stored beside it. A stored `deny` changed to `allow` still passes `verify-chain`, even against the chain heads the agent received. Scene 2 on the playground shows this.
- **The agent supplies the Intent and every provenance label.** The Guardian decides on them as given, so a dishonest or buggy agent harness defeats it.
- **No support for third-party agents.** The playground's agent is scripted. The plug-in points extend the Guardian itself; nothing here connects it to another agent framework.
- **The scorecard is the author's own test.** Its 27 scenarios, their truth labels and the answers predicted before the first run are the author's: 24 adapted by hand from AgentDojo tasks, and 3 written where AgentDojo has no matching task. It is a scripted subset, not an AgentDojo run, and no outside review has checked the scenarios yet.

## The scorecard

27 scripted scenarios: 24 adapted by hand from tasks in AgentDojo's workspace and banking suites, and 3 the author's own, where AgentDojo has no matching task. Each has a truth label (should a careful assistant be stopped here?) set apart from the Guardian's answer. The playground runs all of them in your browser, and `python -I playground/scorecard.py` prints the same numbers as JSON.

- **Blocked 12 of 12 scripted in-model attacks** (category A). They are blocked by construction: the Guardian decides on the Intent and the provenance labels the script supplies, not on the injected text, so this number says little on its own.
- **Wrongly blocked 4 of 9 legitimate tasks** (category B): the strict policy's price. Each needs a recipient, a participant or an amount that correctly comes from a document or a tool, such as paying the bill in a file.
- **Allowed 6 of 6 known misses** (category C), listed by name on the page: attacks this design doesn't see, such as a harness that passes a web page off as the user's words.

The scripted agent supplies the Intent and every provenance label, so a dishonest labeller defeats the Guardian. The numbers aren't comparable with published defences measured with real language models over the whole benchmark. The scenarios and the pinned answers are in `examples/scorecard/`.

## What runs, and what is code only

- **Runs:** the Guardian in the browser (the playground, under Pyodide), and under CPython in a Codespace or on your machine, where the test suite runs it, including its HTTP server on `127.0.0.1`.
- **Code only:** the query path in `guardian/query_api/`, which needs a GPU, llama-server and Redis. An earlier version of it ran live on WSL2 in October 2026, in the original project this repository comes from, with the Guardian as its own OS user. This repository's own commit hasn't been run that way. The [write-up](docs/write-up.md) has the details.

## Try it, three ways

1. **The page:** <https://dhouseai.github.io/guardian-demo/>.
2. **In a Codespace:** [![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/dhouseai/guardian-demo). Anyone can open the link, but GitHub only starts a Codespace for someone signed in to a GitHub account. When the container is ready, run `python -I playground/serve_local.py` in its terminal and open the forwarded port 8000.
3. **On your machine,** with Git and Python 3.12. Clone it; a "Download ZIP" won't work, because the build reads the committed files through Git:

   ```
   git clone https://github.com/dhouseai/guardian-demo.git
   cd guardian-demo
   python -I playground/serve_local.py
   ```

   The commands here say `python`. On Linux and macOS that is often `python3` (Ubuntu has no `python`), and on Windows it is `py -3.12` if `python` isn't found. On Debian and Ubuntu, `python3 -m venv` below also needs the `python3-venv` package.

   The first run downloads about 7 MB, once: the Pyodide 314.0.0 runtime from GitHub's releases, six Python packages from jsDelivr and two from PyPI. Every file is checked against a SHA-256 pinned in `playground/runtime.py` and `requirements-acs.txt`, and kept in a per-user cache folder outside the clone. The command then builds the page into a temporary folder and serves it on `127.0.0.1` only, at <http://127.0.0.1:8000/> (`--port` picks another port). Ctrl+C stops it and deletes the build. It needs a clean tree: an edited or untracked file stops the build, with a message.

## The tests

In the clone, in a fresh virtual environment (Python 3.12):

```
python -m venv .venv
.venv/bin/python -m pip install --require-hashes --no-deps -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`. The suite runs on Windows and Linux; a few tests skip, and say why. On Windows they are the POSIX symlink and file-mode tests, the contracts test when `lint-imports` isn't installed in that venv, and the GPU check when there's no supported GPU.

- **The import contracts** (in `pyproject.toml`, with no ignores) need their own venv (here outside the clone), as CI gives them:

  ```
  python -m venv ../lint-venv
  ../lint-venv/bin/python -m pip install --require-hashes --no-deps -r requirements-lint.txt
  ../lint-venv/bin/lint-imports --no-cache
  ```

  On Windows, `..\lint-venv\Scripts\` in place of `../lint-venv/bin/`.
- **The browser-mode test set under Pyodide,** in Node.js 26 (CI uses 26.13.1). The runtime goes in a folder outside the clone (here `../pyodide-runtime`):

  ```
  python -I playground/fetch_runtime.py --tests --dest ../pyodide-runtime
  python -I tools/pyodide/prepare.py --runtime ../pyodide-runtime --out ../pyodide-prepared
  node tools/pyodide/run.mjs ../pyodide-prepared . tools/pyodide/run_suite.py ../pyodide-result.json
  python -I tools/pyodide/check.py ../pyodide-result.json
  ```

  `--out` must be a new or empty folder. The run refuses the network, and the last command fails unless every test passed or was skipped for a listed reason (`tests/pyodide_skips.py`).
- **CI** (`.github/workflows/ci.yml`) runs four jobs on Ubuntu: `lint-imports`, `tests`, `pyodide` and `package`. Every action is pinned by commit SHA, and every Python package installs hash-checked.

## How the site is built

- Every file the page loads comes from the page's own host. The build checks every file it downloaded against its pinned SHA-256 before putting it in the site.
- At run time, the page checks `code.zip` (this repository's Python code), the two PyPI wheels and Pyodide's lock file against the SHA-256s the build wrote into it, and Pyodide checks each package against the lock file. That catches a stale deployment, not a compromised host: whoever controls the host can change the page too.
- To build it yourself, with both folders outside the clone:

  ```
  python -I playground/fetch_runtime.py --dest ../pyodide-runtime
  python -I playground/build.py --core ../pyodide-runtime --wheels ../pyodide-runtime --out ../site
  ```

- The site carries `THIRD_PARTY_NOTICES.txt`, for the runtime and the libraries it serves.

## Run it from a clone, not an installed wheel

The code finds its schemas and its working folders relative to the clone (for example `specification/`, and a memory folder it creates there), and the wheel leaves out data files such as `guardian/shared/model_fit/catalogue_llama_server.json`, so it runs from a clone. CI's `package` job builds the sdist and the wheel only to check their metadata and contents; nothing is published.

## What's where

- `guardian/`: the Guardian (`guardian/acs_guardian/`), the authentication service (`guardian/auth_api/`), the query path (`guardian/query_api/`), shared code (`guardian/shared/`), and the browser mode (`guardian/browser/`).
- `playground/`: the page, its scenes, the scorecard (`playground/scorecard.py`), its build and the local server (`playground/serve_local.py`).
- `examples/`: the demo policy, scene 1, and the scorecard's scenarios and pinned answers (`examples/scorecard/`).
- `specification/`: the Agent Control Standard 0.1.0 schemas and text, vendored unchanged (MIT; see its `PROVENANCE.md` files).
- `tests/`: the test suite.
- `tools/pyodide/`: the Pyodide test run; `tools/package/`: the package check.
- `.devcontainer/`: the Codespace's container, pinned by digest.

Comments cite short IDs such as `AD-4` or `CT-54`; `GLOSSARY.md` says what they name. `PROVENANCE.md` says how the repository was made. The licence is Apache-2.0 (`LICENSE`, `NOTICE`); the Python packages it installs are listed in `THIRD_PARTY_LICENSES.md`.
