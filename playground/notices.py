# component: playground
# role: playground_third_party_notices
# consumes: playground/licences/ (as committed), the wheels the site serves
# produces: LICENCES, RUNTIME, wheel_licence, notices (THIRD_PARTY_NOTICES.txt's bytes)
# db_role: none

"""THIRD_PARTY_NOTICES.txt for the playground's site (D-4d d.2b). Standard library only.

The site serves Pyodide's core files and eight wheels unchanged, and their licences
go with them. The build stops if any is missing:
- `RUNTIME`: Pyodide and what is compiled or bundled into its core files (read from
  Pyodide's build files at the `PYODIDE_VERSION` tag: `Makefile.envs`, `cpython/Makefile`,
  `cpython/Setup.local`). The release's files carry no licence texts, so each is
  committed under `playground/licences/` exactly as read from the pinned source
  named here (`-text` in .gitattributes), with its SHA-256.
- each wheel: the licence its own METADATA states and the licence files in its
  .dist-info, read from the wheel the site serves."""

import email.parser
import io
import zipfile

from playground import runtime
from playground.runtime import BuildError, sha256

# The Pyodide release RUNTIME was read for. A bump of runtime.VERSION stops the build until
# the build files are read again and RUNTIME, its texts and this line are updated.
PYODIDE_VERSION = "314.0.0"
LICENCES = "playground/licences"
RAW = "https://raw.githubusercontent.com/"
PYODIDE = RAW + "pyodide/pyodide/717db5e24fc6602393d194bdcd396554aa4fa90f/"
CPYTHON = RAW + "python/cpython/df793163d5821791d4e7caf88885a2c11a107986/"
EMSCRIPTEN = RAW + "emscripten-core/emscripten/285c424dfa9e83b03cf8490c65ceadb7c45f28eb/"
WASM = "pyodide/pyodide.asm.wasm"
JS = "pyodide/pyodide.mjs, pyodide/pyodide.asm.mjs"

# (what, its licence, where it is in the site, the text's file, read from, the text's SHA-256)
RUNTIME = (
    (f"Pyodide {PYODIDE_VERSION}", "MPL-2.0; source: https://github.com/pyodide/pyodide/tree/"
     f"{PYODIDE_VERSION}", f"pyodide/ (all of it), {WASM}, {JS}, pyodide/python_stdlib.zip",
     "pyodide-LICENSE", PYODIDE + "LICENSE",
     "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5"),
    (f"stackframe and error-stack-parser, as vendored in Pyodide {PYODIDE_VERSION}", "MIT", JS,
     "pyodide-stackframe-LICENSE", PYODIDE + "src/js/vendor/stackframe/LICENSE",
     "899da9d991cb211a3642b84e82a9ae0b4b4e44546fd207e34d7d4ec2eb40f420"),
    ("hiwire, commit 6a1e6728", "MPL-2.0; source: https://github.com/pyodide/hiwire/tree/"
     "6a1e67280a15d929ebeceee54a6358c9c8d5f697", WASM, "pyodide-LICENSE",
     RAW + "pyodide/hiwire/6a1e67280a15d929ebeceee54a6358c9c8d5f697/LICENSE",
     "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5"),
    ("CPython 3.14.2", "PSF-2.0", f"{WASM}, pyodide/python_stdlib.zip", "cpython-LICENSE",
     CPYTHON + "LICENSE", "b0e25a78cffb43f4d92de8b61ccfa1f1f98ecbc22330b54b5251e7b6ba010231"),
    ("Software incorporated in CPython 3.14.2 (libmpdec, expat, HACL* and others)",
     "each as its section states", f"{WASM}, pyodide/python_stdlib.zip", "cpython-license.rst",
     CPYTHON + "Doc/license.rst",
     "c695d550b135e53e38807e76496d1db17d22c40e461d1f3f354c86188d3305dd"),
    ("libffi, commit f08493d2", "MIT", WASM, "libffi-LICENSE",
     RAW + "libffi/libffi/f08493d249d2067c8b3207ba46693dd858f95db3/LICENSE",
     "2c9c2acb9743e6b007b91350475308aee44691d96aa20eacef8e199988c8c388"),
    ("SQLite 3.39.0", "public domain (the text is lines 1-9 of src/sqlite.h.in)", WASM,
     "sqlite-blessing.txt",
     RAW + "sqlite/sqlite/47d8c40ca522babfadf3f774d9869cf5f6a5896e/src/sqlite.h.in",
     "fa1f26185c2210e7b6e333829a03b8ca6a4180b36381d4b1b6dc1c09077c2f87"),
    ("liblzma, from XZ Utils 5.2.2", "public domain", WASM, "xz-COPYING",
     RAW + "xz-mirror/xz/9815cdf6987ef91a85493bfcfd1ce2aaf3b47a0a/COPYING",
     "c4f8e14fafe458d84808a4cd8b69f94673ebe2bf8fc992291629a69ac12218f8"),
    ("Zstandard 1.5.7", "BSD-3-Clause (offered as BSD-3-Clause or GPL-2.0; used under "
     "BSD-3-Clause)", WASM, "zstd-LICENSE",
     RAW + "python/cpython-source-deps/eef946ae8cf1591c0e5cc5f43486210768647c2e/LICENSE",
     "7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8"),
    ("zlib 1.3.1", "Zlib", WASM, "zlib-LICENSE",
     RAW + "madler/zlib/51b7f2abdade71cd9bb0e7a373ef2610ec6f9daf/LICENSE",
     "845efc77857d485d91fb3e0b884aaa929368c717ae8186b66fe1ed2495753243"),
    ("bzip2 1.0.6", "bzip2-1.0.6", WASM, "bzip2-LICENSE",
     RAW + "emscripten-ports/bzip2/60ce9dfe9a75f7ee92956aba8a83d1a37625bc1d/LICENSE",
     "4919cfb14a73cd64fcef67b107613970cf1659a09aa675dba31314f373bc7204"),
    ("Emscripten 5.0.3", "MIT OR NCSA", f"{WASM}, {JS}", "emscripten-LICENSE",
     EMSCRIPTEN + "LICENSE", "620a78084fc7ca97c0b5dea9abf891f3ffcadfdbf305276f099c9c4e12fc1d86"),
    ("musl libc, in Emscripten 5.0.3", "MIT", WASM, "musl-COPYRIGHT",
     EMSCRIPTEN + "system/lib/libc/musl/COPYRIGHT",
     "f9bc4423732350eb0b3f7ed7e91d530298476f8fec0c6c427a1c04ade22655af"),
    ("libc++, in Emscripten 5.0.3", "Apache-2.0 WITH LLVM-exception", WASM,
     "llvm-libcxx-LICENSE.TXT", EMSCRIPTEN + "system/lib/libcxx/LICENSE.TXT",
     "539dd7aed86e8a4f12cbdd0e6c50c189c7d74847e4fecc64ce2c6ee3a01da38b"),
    ("libc++abi, in Emscripten 5.0.3", "Apache-2.0 WITH LLVM-exception", WASM,
     "llvm-libcxxabi-LICENSE.TXT", EMSCRIPTEN + "system/lib/libcxxabi/LICENSE.TXT",
     "e2b35be49f7284a45b7baca8fc7b3ab7440e7902392b2528a457816b5bb2a15c"),
    ("compiler-rt, in Emscripten 5.0.3", "Apache-2.0 WITH LLVM-exception", WASM,
     "llvm-compiler-rt-LICENSE.TXT", EMSCRIPTEN + "system/lib/compiler-rt/LICENSE.TXT",
     "1a8f1058753f1ba890de984e48f0242a3a5c29a6a8f2ed9fd813f36985387e8d"),
    ("libunwind, in Emscripten 5.0.3", "Apache-2.0 WITH LLVM-exception", WASM,
     "llvm-libunwind-LICENSE.TXT", EMSCRIPTEN + "system/lib/libunwind/LICENSE.TXT",
     "b5efebcaca80879234098e52d1725e6d9eb8fb96a19fce625d39184b705f7b6d"),
)

HEADER = b"""Third-party software in this site

This site, the Guardian playground, serves the software below unchanged, each
under its own licence. Each entry names the files it is in, its licence, and
where the licence text was read; the text follows. playground/build.py writes
this file and stops if any licence text is missing.
"""
RULE = b"=" * 78


def wheel_licence(site_path: str, data: bytes) -> tuple:
    """(name and version, the licence its METADATA states, [(path, text)] of the
    licence files in its .dist-info), or BuildError if either is missing."""
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        names = wheel.namelist()
        info = [n for n in names if n.count("/") == 1 and n.endswith(".dist-info/METADATA")]
        if len(info) != 1:
            raise BuildError(f"{site_path} has no single .dist-info/METADATA")
        dist = info[0].rpartition("/")[0] + "/"
        meta = email.parser.BytesParser().parsebytes(wheel.read(info[0]), headersonly=True)
        classifiers = [c.split(" :: ")[-1] for c in meta.get_all("Classifier") or []
                       if c.startswith("License ::")]
        field = (meta.get("License") or "").strip()  # a name, or sometimes a whole text
        stated = (meta.get("License-Expression") or ("" if "\n" in field else field)
                  or "; ".join(classifiers) or ("as in the text below" if field else ""))
        files = sorted(n for n in names if n.startswith(dist) and not n.endswith("/") and (
            n.startswith(dist + "licenses/")
            or n[len(dist):].upper().startswith(("LICEN", "COPYING", "NOTICE"))))
        if not stated or not files:
            raise BuildError(f"{site_path} states no licence or carries no licence file")
        return f"{meta['Name']} {meta['Version']}", stated, [(n, wheel.read(n)) for n in files]


def _entry(title: str, licence: str, where: str, source: str, text: bytes, seen: dict) -> bytes:
    lines = [RULE, title.encode(), b"Licence: " + licence.encode(), b"In this site: " +
             where.encode(), b"Text read from: " + source.encode(), b"-" * 78]
    if text in seen:
        lines.append(f"The same text as for {seen[text]}, above.\n".encode())
    else:
        seen[text] = title
        lines.append(text if text.endswith(b"\n") else text + b"\n")
    return b"\n".join(lines)


def notices(licence_files: dict, wheels: dict) -> bytes:
    """licence_files: {path: bytes} under LICENCES, as committed; wheels: {site path:
    bytes} for every wheel the site serves. Returns THIRD_PARTY_NOTICES.txt's bytes."""
    out, seen = [HEADER], {}
    if runtime.VERSION != PYODIDE_VERSION:
        raise BuildError(f"the site serves Pyodide {runtime.VERSION}, but notices.RUNTIME "
                         f"was read for {PYODIDE_VERSION}")
    listed ={f"{LICENCES}/{entry[3]}" for entry in RUNTIME}
    if set(licence_files) != listed:
        raise BuildError(f"{LICENCES} doesn't hold exactly the texts notices.RUNTIME lists")
    for title, licence, where, name, source, digest in RUNTIME:
        text = licence_files[f"{LICENCES}/{name}"]
        if sha256(text) != digest:
            raise BuildError(f"{LICENCES}/{name} isn't the text read from {source}")
        out.append(_entry(title, licence, where, source, text, seen))
    for site_path, data in sorted(wheels.items()):
        title, stated, files = wheel_licence(site_path, data)
        for path, text in files:
            out.append(_entry(title, stated, site_path, f"the wheel's {path}", text, seen))
    return b"\n".join(out)
