# Third-party licences

The Python packages this repository installs, with their licences. None is included in the repository: `pip` installs them from PyPI, hash-checked, from `requirements-dev.txt` (the tests and everything the code imports) and `requirements-lint.txt` (the import-contract check). That makes 45 distinct packages: 38 in `requirements-dev.txt` and 9 in `requirements-lint.txt`, with 2 in both. `requirements-acs.txt` adds none: its 7 are all in `requirements-dev.txt`.

**How this was read (2026-11-05):** two fresh Python 3.12 virtual environments on Linux, each made with `pip install --require-hashes --no-deps -r <file>` and nothing else. Each installed distribution's metadata was read with `importlib.metadata`: `License-Expression`, then `License`, the `License ::` classifiers, and the licence files in its `.dist-info`. Where the metadata gives no SPDX identifier, the licence column is the licence file's text, matched to its SPDX name.

**Use:**
- *runtime*: imported by `guardian/`, or required by a package that is;
- *test*: needed only by the test suite (the `test` extra);
- *lint*: needed only by the import-contract check (the `lint` extra).

| Package | Version | Licence (SPDX) | Read from | Use |
| --- | --- | --- | --- | --- |
| `annotated-doc` | 0.0.5 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `annotated-types` | 0.8.0 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `anyio` | 4.15.1 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `argon2-cffi` | 25.1.0 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `argon2-cffi-bindings` | 26.1.0 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `attrs` | 26.1.0 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `certifi` | 2026.7.22 | MPL-2.0 (see below) | `License: MPL-2.0`; `licenses/LICENSE` | test |
| `cffi` | 2.1.1 | MIT-0 | `License-Expression`; `licenses/LICENSE` | runtime |
| `click` | 8.4.2 | BSD-3-Clause | `License-Expression`; `licenses/LICENSE.txt` | lint |
| `colorama` | 0.4.6 | BSD-3-Clause | licence file and classifier; `licenses/LICENSE.txt` | lint (pytest and click also use it on Windows) |
| `cryptography` | 50.0.1 | Apache-2.0 OR BSD-3-Clause | `License-Expression`; `licenses/LICENSE`, `licenses/LICENSE.APACHE`, `licenses/LICENSE.BSD` | runtime |
| `dnspython` | 2.8.0 | ISC | `License: ISC`; `licenses/LICENSE` | runtime |
| `email-validator` | 2.3.0 | Unlicense | `License: Unlicense`; `licenses/LICENSE` | runtime |
| `fakeredis` | 2.38.0 | BSD-3-Clause | `License-Expression`; `licenses/LICENSE` | test |
| `fastapi` | 0.141.1 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `grimp` | 3.17 | BSD-2-Clause | `License: BSD 2-Clause License`; `licenses/AUTHORS.rst`, `licenses/LICENSE` | lint |
| `h11` | 0.16.0 | MIT | `License: MIT`; `licenses/LICENSE.txt` | test |
| `httpcore` | 1.0.9 | BSD-3-Clause | `License-Expression`; `licenses/LICENSE.md` | test |
| `httpx` | 0.28.1 | BSD-3-Clause | `License: BSD-3-Clause`; `licenses/LICENSE.md` | test |
| `idna` | 3.19 | BSD-3-Clause | `License-Expression`; `licenses/LICENSE.md` | runtime |
| `import-linter` | 2.15 | BSD-2-Clause | `License: BSD 2-Clause License`; `licenses/LICENSE` | lint |
| `iniconfig` | 2.3.0 | MIT | `License-Expression`; `licenses/LICENSE` | test |
| `jsonschema` | 4.25.1 | MIT | `License-Expression`; `licenses/COPYING` | runtime |
| `jsonschema-specifications` | 2025.9.1 | MIT | `License-Expression`; `licenses/COPYING` | runtime |
| `lupa` | 2.8 | MIT | licence file (`License: MIT style`; the file is MIT for Lupa and for the bundled Lua); `licenses/LICENSE.txt` | test |
| `markdown-it-py` | 4.2.0 | MIT | licence file and classifier; `licenses/LICENSE`, `licenses/LICENSE.markdown-it` | lint |
| `mdurl` | 0.1.2 | MIT | licence file and classifier; `LICENSE` | lint |
| `packaging` | 26.3 | Apache-2.0 OR BSD-2-Clause | `License-Expression`; `licenses/LICENSE`, `licenses/LICENSE.APACHE`, `licenses/LICENSE.BSD` | test |
| `pluggy` | 1.6.0 | MIT | `License: MIT`; `licenses/LICENSE` | test |
| `protobuf` | 7.36.1 | BSD-3-Clause | `License: 3-Clause BSD License`; `LICENSE` | runtime |
| `pycparser` | 3.0 | BSD-3-Clause | `License-Expression`; `licenses/LICENSE` | runtime |
| `pydantic` | 2.13.5 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `pydantic-core` | 2.46.5 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `pygments` | 2.21.0 | BSD-2-Clause | `License-Expression`; `licenses/AUTHORS`, `licenses/LICENSE` | test, lint |
| `pyjwt` | 2.13.0 | MIT | `License-Expression`; `licenses/AUTHORS.rst`, `licenses/LICENSE` | runtime |
| `pytest` | 9.1.1 | MIT | `License-Expression`; `licenses/LICENSE` | test |
| `redis` | 8.1.0 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `referencing` | 0.37.0 | MIT | `License-Expression`; `licenses/COPYING` | runtime |
| `rfc8785` | 0.1.4 | Apache-2.0 | licence file and classifier; `LICENSE` | runtime |
| `rich` | 15.0.0 | MIT | `License: MIT`; `licenses/LICENSE` | lint |
| `rpds-py` | 2026.6.3 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |
| `sortedcontainers` | 2.4.0 | Apache-2.0 | `License: Apache 2.0`; `LICENSE` | test |
| `starlette` | 1.6.0 | BSD-3-Clause | `License-Expression`; `licenses/LICENSE.md` | runtime |
| `typing-extensions` | 4.16.0 | PSF-2.0 | `License-Expression`; `licenses/LICENSE` | runtime, lint |
| `typing-inspection` | 0.4.4 | MIT | `License-Expression`; `licenses/LICENSE` | runtime |

**By licence:** MIT 24; BSD-3-Clause 9; BSD-2-Clause 3; Apache-2.0 2; Apache-2.0 OR BSD-3-Clause 1; Apache-2.0 OR BSD-2-Clause 1; MIT-0 1; ISC 1; Unlicense 1; PSF-2.0 1; MPL-2.0 1.

**By use:** runtime 26 (one also lint); test 12 (one also lint); lint only 7.

## certifi (MPL-2.0)

`certifi` is the only package here under a copyleft licence. The Mozilla Public License 2.0 is a weak, file-level copyleft: its conditions apply to changed MPL-covered files, not to the code that uses them. This repository doesn't include, change or redistribute `certifi`. It's a test-only, indirect dependency: `httpx` and `httpcore`, which `fastapi.testclient` needs, require it, and no code in `guardian/` imports it. It was reviewed and accepted on that basis.

## Material inside the repository

The third-party material that **is** in the repository (the ACS 0.1.0 specification under MIT and the RFC 8785 test vectors under Apache-2.0) is listed in `NOTICE` and `PROVENANCE.md`, with each folder's own licence file.

## What the playground's site redistributes

The playground's static site (`playground/build.py`, published by `.github/workflows/pages.yml`) serves Pyodide's core files and eight wheels to every visitor, **unchanged**. None of them is in the repository: `playground/fetch_runtime.py` downloads them at build time, each checked against a pinned hash. The build writes their licences into the site as `THIRD_PARTY_NOTICES.txt` (`playground/notices.py`), and the page's footer links it. Two of the wheels are Pyodide's own builds, at other versions than the table above (`rpds-py` 0.30.0, `typing-extensions` 4.15.0).

| What | Version | Licence (SPDX) | In the site |
| --- | --- | --- | --- |
| Pyodide | 314.0.0 | MPL-2.0 | `pyodide/`: the core files |
| CPython | 3.14.2 | PSF-2.0 | `pyodide.asm.wasm`, `python_stdlib.zip` |
| Compiled or bundled into the core files: hiwire (MPL-2.0), libffi, SQLite 3.39.0, liblzma 5.2.2, Zstandard 1.5.7, zlib 1.3.1, bzip2 1.0.6, Emscripten 5.0.3 with musl, libc++, libc++abi, compiler-rt and libunwind, stackframe | as listed | each in `playground/notices.py` | `pyodide.asm.wasm`, `pyodide.mjs`, `pyodide.asm.mjs` |
| `attrs` | 26.1.0 | MIT | `pyodide/` |
| `jsonschema-specifications` | 2025.9.1 | MIT | `pyodide/` |
| `referencing` | 0.37.0 | MIT | `pyodide/` |
| `rpds-py` | 0.30.0 | MIT | `pyodide/` |
| `six` | 1.17.0 | MIT | `pyodide/` |
| `typing-extensions` | 4.15.0 | PSF-2.0 | `pyodide/` |
| `jsonschema` | 4.25.1 | MIT | `wheels/` |
| `rfc8785` | 0.1.4 | Apache-2.0 | `wheels/` |

**How this was read (2026-12-08):** the wheels' licences from each wheel's own `METADATA` and licence files, which the build reads again every time; what is compiled into the core from Pyodide's build files at the 314.0.0 tag (`Makefile.envs`, `cpython/Makefile`, `cpython/Setup.local`), with the versions of zlib 1.3.1, bzip2 1.0.6 and SQLite 3.39.0 also found as strings in `pyodide.asm.wasm`. The release's files carry no licence texts, so each runtime text is committed under `playground/licences/` exactly as read from its pinned source (`-text` in `.gitattributes`); `playground/notices.py` names each source and checks each text's SHA-256.

**MPL-2.0 (Pyodide, hiwire):** the site redistributes both unchanged, in executable form. The notices carry the licence text and link each one's source at the version served.
