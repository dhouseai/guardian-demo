# ACS v0.1.0 schemas: provenance (F16-T01, 2026-10-15)

This directory is a byte-identical copy of the 43 JSON schemas of the **Agent Control Standard (ACS) specification 0.1.0**, vendored for the original project's ACS work (task F16-T01). Do not edit these files. Do not mix in files from any later release.

| Item | Value |
| --- | --- |
| Upstream repository | `https://github.com/genai-security-project/agent-control-standard` |
| Pinned commit | `f46d260d22fe6d6ad71e4d979be7e25d063c468e`, "Integrate canonical v0.1.0 (#2)", 2026-06-05. Its `version.txt` reads `0.1.0` |
| Root tree at the pin | `10dc17bda0e1130023ca44a507d04cf7ecd538a7` |
| Source directory | `specification/v0.1.0/` at the pin, tree `2773185e77ec6e74af6e9201c76bb3fd4b25d6cd` (43 `.json` files) |
| Path mapping | upstream `specification/v0.1.0/<path>` is vendored here as `specification/acs/v0.1.0/<path>` |
| Same bytes in | release tag `v0.1.1` (commit `1af1f92c1e445cf5ffa662515f83275de6eb603e`), whose `specification/v0.1.0` tree is the same `2773185e…` |
| **Not** this snapshot | `v0.1.2` and `v0.1.3` (and `main`) changed files inside `specification/v0.1.0` without renaming it. Nothing from them is here |
| Retrieval | 2026-10-15, offline, from a full local clone made on 2026-10-14 (no network access in this task). Every file was written from its raw Git blob (`git show f46d260:<path>`), never from an autocrlf checkout or archive |
| Line endings | LF, exactly as upstream. The repository's `.gitattributes` marks `specification/acs/v0.1.0/**` as `-text`, so Git never converts these files |

## Integrity

`MANIFEST.sha256` holds one line per schema, `<sha256 of the raw blob> *specification/v0.1.0/<path>`, sorted by path (byte order), each ending in LF. The paths are the **upstream** paths, and the file's own SHA-256 is the manifest hash recorded when the snapshot was taken:

`9dc9c378eabd4e7438468fb612ce2dc409c0a599cef63bfa5931f9e2c1d8ed1c`

To check a vendored file, strip the leading `specification/v0.1.0/` from its manifest path and hash `specification/acs/v0.1.0/<path>`. Not to be confused with `c9a27855…`, which was computed over CRLF-converted copies.

## Licence

`LICENSE.txt` is the upstream licence file at the pinned commit, copied from its raw blob: the **MIT License**, "Copyright (c) 2026 Agent Control Standard" (SHA-256 `d6f8de797e7715cb00b8420a8fb708b3369596e65d7aa9d052e40674bf8865c9`). This snapshot was obtained under it.

From release `v0.1.1`, upstream relicensed `specification/**` under Apache-2.0 (its `LICENSING.md`), with the same bytes for these files. Its "License history" says releases up to and including v0.1.0 were published under MIT and that grant stands.
