# Provenance

This repository holds a guardian that checks an agent's steps against a policy and keeps a SHA-256 hash-chained record of the steps, whose chain heads travel in HMAC-signed replies, with the parts it needs to run as a demo. The code was written by Nolan Docherty with an AI coding assistant (Claude Code): the author set the design, made every recorded decision, set the gates and checked the results. It comes from the author's earlier private project. It is published under the Apache License, Version 2.0 (`LICENSE`, `NOTICE`).

## How the repository was made

1. **A snapshot.** One commit of the earlier project was exported with `git archive`, so only committed files were copied. Nothing outside the archive was added.
2. **Deletion by allow-list.** Every file that wasn't on a list of what the guardian and its tests need was deleted. Of about 1,000 files, about 400 were kept.
3. **Three code cuts**, so the kept code no longer depends on deleted parts:
   - two HTTP routes for features not in this repository were removed from the query service, with the request types and imports they used;
   - two small authentication helpers were moved, unchanged, into the authentication module the kept code already used;
   - a file-lock class was moved, unchanged, into a module of its own.
4. **The package as it is now.** The source package was renamed `guardian`. Then:
   - the configuration (the tool map and the policy) became data files;
   - import contracts, CI and hash-pinned dependency lists were added;
   - the stale comments were updated;
   - fixes from code reviews were applied.

The history of this repository starts after step 3. Earlier history isn't included.

Some comments, names and identifiers still come from the earlier project. Later steps remove or explain them.

## Third-party material

These folders are byte-identical copies of upstream files at a pinned commit. Each has its own `PROVENANCE.md`, licence file and `MANIFEST.sha256`, and the tests check them against their manifest. `.gitattributes` keeps their line endings as upstream.

| Folder | What it is | Licence |
| --- | --- | --- |
| `specification/acs/v0.1.0/` | The 43 JSON schemas of the Agent Control Standard (ACS) 0.1.0 | MIT, `LICENSE.txt` |
| `specification/acs/v0.1.0-text/` | The ACS 0.1.0 specification text | MIT, `LICENSE.txt` |
| `tests/fixtures/acs/rfc8785/` | The RFC 8785 test vectors | Apache-2.0, `LICENSE` |

## Licence file

`LICENSE` is the Apache License 2.0 text, taken unchanged from the `cryptography` 50.0.1 wheel (`LICENSE.APACHE`), one of the hash-pinned packages in `requirements-dev.txt`. Its SHA-256 is `aac73b3148f6d1d7111dbca32099f68d26c644c6813ae1e4f05f6579aa2663fe`.

The Python packages the code installs are listed with their licences in `THIRD_PARTY_LICENSES.md`.
