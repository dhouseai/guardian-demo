# Glossary: the IDs in comments and docstrings

Many comments and docstrings here cite short IDs such as `AD-4`, `F16-T03`, `CT-54` or `Phase 3 Q2`. They come from the author's design records: the task lists, decision logs, specifications and review notes kept while the code was written, in the earlier private project this repository is derived from (see `PROVENANCE.md`).

**Those records aren't published.** The IDs are kept so that comments about the same thing can be found together: every comment that cites `AD-4` is about the same decision. Each comment still says the reason itself, so an ID is never needed to understand the code. Where a comment says something is "not in this repository", it means code or a document that stayed in the original project.

## Tickets, phases and steps

| ID | What it names |
|---|---|
| `HERA-nnn` | A milestone ticket of the original project. Suffixes narrow it: `-SUB-n` a sub-task, `-BUG-n` a bug ticket, `-SP-n` a spike (a measurement run). `HERA-REM-nnn` is a remediation ticket, and `HERA-SEC-…-nnn` a numbered security requirement |
| `SUB-n`, `BUG-n`, `SP-n` | The same, with the ticket prefix left out because the module's header already names it |
| `Milestone n`, the `m24` in a test file name | A milestone (the same number as its `HERA-0nn` ticket) |
| `Phase n` | A phase of the original project's delivery plan (Phase 3: the model boundary; Phase 4: MVP and stability) |
| `P4-Sn`, `Sn` | A step of Phase 4 (or, after `Phase 3`, of Phase 3). `P4-S2-FC` is step 2's fit-check design |
| `P4-SEC` | Phase 4's security workstream. `Fnn` (`F01` to `F17`, `F10b`) is one of its findings; `F16` is the one that built the ACS Guardian |
| `GAP-nn` | A row of the security workstream's coverage-gap list |
| `S1-nn`, `S2-nn` (with a letter, such as `S2-04a`) | A step of the delivery roadmap's Stage 1 (specifications) or Stage 2 (the code split into packages) |
| `D-0` to `D-6` (with a letter, such as `D-1a` or `D-5c`), `SCR-1a` to `SCR-4` | The steps that made this repository from the original project (`D-0` to `D-2`, see `PROVENANCE.md`), then added its browser mode, playground and publishing (`D-3` to `D-6`) and its scorecard (`SCR-1a` to `SCR-4`) |

## Decisions

| ID | What it names |
|---|---|
| `CT-n` | An entry in the original project's decision register |
| `C-nn` | A numbered item in a design record: in the delivery roadmap, a commercial or product item; in the Guardian build's design record, a row of its conformance matrix |
| `DL-n` | A rule of the delivery roadmap's decision list. `DL-6`: no new dependency or tool without approval |
| `AD-n` | An architecture decision of the Guardian build (`AD-1` to `AD-10`) |
| `Qn`, `Q-n` | A numbered question that the owner settled. `Phase 3 Q1` to `Q4` are Phase 3's questions (the VRAM budget, the tier, model identity, weight checks); `Q10`, `Q17` and `Q21` are later ones (the Guardian as its own OS user, anonymous storage, the pinned build) |
| `Dn`, `D-nn` | A decision of the ticket or phase the comment names (for example `D13`: llama.cpp everywhere; `D-09`: the live model roles) |
| `S4-Dn`, `S5-Dn` | A decision of Phase 4's step 4 (verified runs) or step 5 (session ownership) |
| `R-n` | A decision row of this repository's own preparation (`R-1` to `R-81`) |
| `W-n` | A wording rule of the scorecard's design (`W-1` to `W-4`); `W-4`: say that the scripted agent supplies the Intent and every provenance label |
| `U2-n` | A decision row of the runner-pool and tenancy specification (`S1-03c`), recorded under `CT-30` (for example `CT-30 U2-4`: the defaults at Community) |
| `Rn` | A rule of the GPU-lease design (for example `R3`: the maximum hold; `R4`: finish the work and flag it) |
| `An` (`A2`, `A6`, `A7`) | An item from a milestone's close-out list |

## The Guardian build (F16)

| ID | What it names |
|---|---|
| `F16-Tnn`, `Tnn` | A task in the Guardian build's task list (`T01` to `T17`), for example `T02` the wire primitives, `T03` the server |
| `T02-n`, `T02 spec §n`, `P1` to `P7` | A rule, a section or a decoding step of the `T02` wire-primitives specification |
| `FCn` | A numbered case (`FC1` to `FC14`) in the build's conformance matrix |
| `OI-n` | A numbered point found when the pinned ACS sources were re-read for the `T02` specification |
| `X-nn` | A requirement of the build, with the task that meets it |
| `S-nn` (two digits) | One of the ACS specification's SHOULD-level statements that the build takes up (`S-01` to `S-08`) |
| `U-n` | A point the pinned ACS specification leaves uncertain |
| `R2-n` | A finding of the build's second code review |
| "decomposition §…", "the F16 brief", "Test Schema §n" | A section of the build's design record, the owner's brief for it, and its test schema |

## The plug-in and packaging specifications

| ID | What it names |
|---|---|
| `A-n`, `H-n`, `AC-n` | A rule of the plug-in compatibility rules (`S1-03a`): `A-n` the plug-in's declaration, `H-n` the start-up health check, `AC-n` an acceptance criterion |
| `S-n`, `O-n` (one digit) | A class rule of the same document: which class a plug-in point has at each tier |
| `EV-n` | A rule of the evolution-engine contract (`S1-03d`) |
| `EP-n`, `V-n`, `PK-n`, `N-n`, `Q-n` | A rule of the packaging specification (`S1-05`): `EP-n` the plug-in entry points, `V-n` the shared version, `PK-n` the package layout, and its numbered points `N-n` and `Q-n` |
| `I-n` | A placement rule: which package a module goes in |
| `G-n`, `E-n`, `RP-n`, `R-0.n` | A rule of the step-gate contract (`S1-03b`): `G-n` a gated turn, `E-n` the three core outcomes, `RP-n` gated replay, `R-0.n` its relationship to `S1-03a` |
| `CM-n` | A rule of the test-marker specification, which assigns tests to packages |
| `Vn` (`V1` to `V8`) | A condition of a verified run, listed in `guardian/shared/verified_run.py` |

## Names kept from the original project

Names that you set or read when running the demo use a `GUARDIAN_` or `guardian-` prefix:
- the environment variables (`GUARDIAN_ACS_KEYRING`, `GUARDIAN_JWT_…` and the rest);
- the policy id `guardian-baseline`;
- the file formats `guardian-policy-v1`/`-v2` and `guardian-keyring-v1`;
- the default accounts `guardian-acs` and `guardian-acs-key`.

Other names keep the original project's `hera`/`HERA` prefix on purpose. Renaming them would change a protocol, a fixed test value or generated code, and gain nothing for a demo:

| Name | Why it stays |
|---|---|
| `hera_session_id`, `hera_tenant_id`, the `X-HERA-…` headers | Fields of the protocol between the query path and the Guardian, checked on both sides and in many tests |
| `hera://…`, `urn:hera:…`, `hera:jwt-capability-scope`, `"provider": "hera"` | Resource and tool names inside ACS messages. They are opaque identifiers that the policy matches on |
| `hera.plugins`, `hera_plugin`, `hera-core`, `hera-gateway`, `hera-fleet` | The plug-in contract: the entry-point group, the attribute a plug-in exports, and the distribution names the version check expects |
| The KDF label `HERA ACS v0.1.0 HMAC-SHA256 session key` | Part of the session-key derivation. A fixed test vector pins it |
| The `hera.consumer.v1` proto package | Compiled into the generated `_pb2` modules, which aren't regenerated here |
| `hera-query-api` | The query path's agent id on the ACS wire |
| Thread names, `User-Agent` strings, the `%LOCALAPPDATA%\hera` install folder | Internal, or seen only by the server being called |
| Test data (`hera-fake`, `hera-one` and others) and Python identifiers | Synthetic values and names, with no effect outside the tests |
| `HERA` in comments and docstrings | Prose that names where a design came from |

## Other references

| Reference | What it is |
|---|---|
| "the roadmap", "the master spec", "a handover rule" | The original project's delivery roadmap, its master specification, and a working rule from its session notes |
| "the decision report", "the close-out" | A step's written decision record, and a milestone's close-out list |

The vendored folders' own `PROVENANCE.md` files (`specification/acs/…`, `tests/fixtures/acs/rfc8785/`) use the same IDs.
