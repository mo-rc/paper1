# Patch 08 — interim fail-closed release boundary

Base: eb84896a19e7bab5b0cbc4a192994dac74b67f89. READ: docs/p12b_freeze_amendment.md and docs/spec.md A8 require approval before P13. The CLI now refuses all configs under configs/p12b (including nested paths), all non-provisional configs and budgets >=200000, including copies outside the candidate directory. This deliberately conservative CLI restriction may also block unrelated large or non-provisional runs until a separate release mechanism is reviewed. It is not a security sandbox: direct Python calls remain available for existing tests and must not be used to launch production experiments. No approval mechanism, held-out evaluator, or production statistical adapter is enabled here.

Outstanding decisions from PATCH_07_README.md remain unresolved. Do not interpret this patch as a freeze or training authorization. No changes to candidate files, physics, checker, objective or splits.

## Candidate full-V adapter

`src/ub_rl/p12b_validation.py` consumes an independently supplied SHA-256-bound synthetic manifest. Requires the exact four-entry, ten-seed matrix and three checkpoints per run; verifies metadata and checkpoint digests, run identity, run commit and expected normalized config hash, V reference and metadata digests, split digest, and ordered context coverage via the existing full-V join. Checkpoint bytes are hashed, not deserialized. Candidate V ranking uses final checkpoint summaries only; ties block selection. The synthetic matrix test mocks the per-checkpoint join (the real join is independently exercised by existing synthetic `test_p12b_eval.py`). The caller-provided manifest is not authenticated, does not establish that a run used its claimed config, and cannot authorize production. No CLI for production is enabled. Future release code must derive expected normalized config hashes from approved release configs, verify the actual frozen commit and artifact collection, and bind the independent manifest to that release.

## Pre-freeze decision register (proposed; not approved)

READ: `docs/spec.md` §§9–12 and A5–A8, `docs/patch_history/PATCH_07_README.md`.

- P1 and P4: propose T1 as the primary in-range population, with T2–T5 results separately descriptive unless a dated amendment specifies otherwise. P1 requires verified design costs on a fixed reference-feasible cohort; no efficiency superiority if required quality/cost comparisons are undefined. P4 needs a predeclared eligible cohort from the exact enumeration, K=50 and V-only temperature selection; report the registered RQ5 threshold independently.
- Missing gaps: retain every reference-feasible context in feasibility denominators; do not impute a zero gap or silently choose complete cases. Proposed conservative treatment: block the affected confirmatory gap claim if any required paired metric is undefined, while reporting descriptive conditional gaps and failure counts. The primary family handling requires approval before test access.
- V selection: propose arithmetic means across all ten seeds at 200k; feasibility, then mean gap, then mean registered calls. Exact tie blocks selection until a deterministic tie rule is approved; the candidate implementation currently uses recorded checker calls and must be reconciled with the registered cost convention for F1 before release.
- P4 comparator: propose original F1-R1 sampled policy (the registered F1 comparator), with R-C exploratory if desired. Freeze sampling temperatures, RNG and per-context accounting before held-out evaluation.
- P2 matched calls: use independently recorded label-generation and training ledger with an approved definition of matched budget. No fixture Boolean qualifies as production evidence.
- N*: require measured one-off and per-design costs, repaired feasibility 1.0, mean gap <=0.5 percentage points and comparator-specific quality equivalence; show individual deployed-seed and all-seed sensitivity. No arithmetic break-even claim without complete provenance.

## Remaining release blockers

1. Project-lead approval of the proposed statistical choices and R-C interpretation; dated freeze amendment and approved config hashes.
2. Approved P13 launch authorization, run/checkpoint/log seals, V selection freeze and no-overwrite/resume policy; then separate held-out evaluator and conventional comparator adapters.
3. P2 matched-call ledger, P4 sample/temperature/reference eligibility pipeline and N* measured cost extraction. Production P1–P4 remains disabled.
4. Full release regression and integrity audit, then explicit P13 authorization. Stage 2 remains separate per A8.

VERIFIED: 50 focused tests passed in 23.40 seconds (test_p12b_validation, test_p12b_freeze_cli_gate, test_p12b_confirmatory, test_p12b_analysis, test_p12b_eval, test_audit_p12b_freeze); integrity audit PASS: 11 split seals, 40 configs, 45 source runs, 180 artifacts, zero errors. Five existing source/test blob hashes compared to the remote base and matched. No full regression or production runs.
