# ACS v0.1.0 specification text: provenance (2026-10-16)

This directory is a byte-identical copy of the **prose of the Agent Control Standard (ACS) specification 0.1.0**: the whole upstream `docs/spec/` tree (22 Markdown files) at the pinned commit. It sits beside the vendored schemas in `../v0.1.0/` (F16-T01), so the normative text the code cites can be read and quoted from the repository. Do not edit these files. Do not mix in files from any later release.

| Item | Value |
| --- | --- |
| Upstream repository | `https://github.com/genai-security-project/agent-control-standard` |
| Pinned commit | `f46d260d22fe6d6ad71e4d979be7e25d063c468e`, "Integrate canonical v0.1.0 (#2)", 2026-06-05 (the same pin as `../v0.1.0/`) |
| Root tree at the pin | `10dc17bda0e1130023ca44a507d04cf7ecd538a7` |
| Source directory | `docs/spec/` at the pin, tree `c000f85ade5e620642a3f49bae6e0e52b8c79032` (22 `.md` files) |
| Path mapping | upstream `docs/spec/<path>` is vendored here as `specification/acs/v0.1.0-text/<path>` |
| Same bytes in | release tag `v0.1.1` (commit `1af1f92c1e445cf5ffa662515f83275de6eb603e`), whose `docs/spec` tree is the same `c000f85a…` |
| **Not** this snapshot | `v0.1.2`, `v0.1.3` and `main`. Nothing from them is here |
| Not included | Everything outside `docs/spec/`: for example `docs/concepts/` (including `intent.md` and `session-lifecycle.md`), `docs/topics/`, `docs/acs.md` and the images under `docs/assets/` |
| Retrieval | 2026-10-16, a full local clone of the upstream repository. Every file was written from its raw Git blob (`git show f46d260:<path>`), never from an autocrlf checkout or archive |
| Line endings | LF, exactly as upstream (the blobs contain no CR). The repository's `.gitattributes` marks `specification/acs/v0.1.0-text/** -text`, so Git never converts these files |

## Integrity

`MANIFEST.sha256` holds one line per prose file, `<sha256 of the raw blob> *docs/spec/<path>`, sorted by path (byte order), each ending in LF. The paths are the **upstream** paths. The manifest's own SHA-256 is:

`b4920717a2d7a0cf87392d4bfafc7aefe31e38a62d0b01a39f7fc78bde777e84`

To check a vendored file, strip the leading `docs/spec/` from its manifest path and hash `specification/acs/v0.1.0-text/<path>`. Rebuilding a Git tree from the 22 files (excluding this file, `MANIFEST.sha256` and `LICENSE.txt`) gives `c000f85a…` again.

## Licence

`LICENSE.txt` is the upstream licence file at the pinned commit, copied from its raw blob: the **MIT License**, "Copyright (c) 2026 Agent Control Standard" (SHA-256 `d6f8de797e7715cb00b8420a8fb708b3369596e65d7aa9d052e40674bf8865c9`), the same file as `../v0.1.0/LICENSE.txt`. This snapshot was obtained under it. From release `v0.1.1`, upstream relicensed `specification/**` under Apache-2.0; releases up to and including v0.1.0 were published under MIT and that grant stands (see `../v0.1.0/PROVENANCE.md`).
