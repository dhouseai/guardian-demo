# RFC 8785 external test vectors: provenance (F16-T02, 2026-10-16)

These files are a byte-identical copy of the JSON Canonicalization Scheme test data published by the RFC 8785 author, the set RFC 8785 Appendix I points to. They are vendored as the external vectors AD-8 makes mandatory. Do not edit them.

| Item | Value |
| --- | --- |
| Upstream repository | `https://github.com/cyberphone/json-canonicalization` |
| Pinned commit | `32a48195b9b20fe67b1795e39e4509f14d860b45` (committer date 2026-10-11) |
| Source | `testdata/input/*.json`, `testdata/output/*.json`, `testdata/outhex/*.txt` (18 files; `testdata` tree `d72d558000eb8f576100822a0d40022b11ad90c1`), and the root `LICENSE` |
| Path mapping | upstream `testdata/<dir>/<file>` is vendored here as `<dir>/<file>`; `LICENSE` as `LICENSE` |
| Retrieval | 2026-10-16, from `raw.githubusercontent.com` at the pinned commit. Every file's Git blob id was recomputed and matched the commit's tree listing (GitHub API) before it was written |
| Line endings | LF, as upstream. `.gitattributes` marks `tests/fixtures/acs/rfc8785/**` as `-text`, so Git never converts them; the `output` files are compared byte for byte |
| Licence | Apache License 2.0, "Copyright 2018 Anders Rundgren" (`LICENSE`, SHA-256 `6821faaddedf2d78c95bb6d98b127e9e616097afd2f6bcc34389f000d13ab12d`) |

## Integrity

`MANIFEST.sha256` holds `<sha256> *<path>` for the 18 vector files and `LICENSE`, sorted by path, LF. Its own SHA-256 is:

`9f7f877b8beac0519976485cf5ed756b63cd117a5e22c0d26a003403c070e61b`

`tests/unit/shared/test_p4_sec_f16_t02_canonical.py` checks the manifest hash, every file against it, and the exact file set (the manifest's 19 paths plus `MANIFEST.sha256` and this file).

## Use

Each `input` file is parsed and canonicalised through `guardian/shared/acs/canonical.py`; the result must equal the `output` file byte for byte, and the `outhex` file must decode to the same bytes. `values.json` contains `1E30`, outside the Guardian's numeric domain (T02 OI-4: floats and integers share ±(2^53−1)), so `canonicalize()` must refuse it while the wrapper's library call must still reproduce the expected output exactly.
