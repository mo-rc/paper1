# Patch 09 — final P12b review evidence and baseline cost audit

Base: `316697857c0a5702bfbf3ea94b88665daf6d0c46` (Patch 08). Preparation only. No scientific amendment accepted, release config created, gate/tag issued, production training or held-out RL evaluation. Stage 2 remains independent under A8.

## Evidence and limits

READ: `docs/spec.md` §§9–12, A5–A8; `docs/p8_plan.md` §§3, 5 (P2 label-cost convention deferred to freeze); `docs/p12b_freeze_amendment.md`; `docs/patch_history/PATCH_07_README.md`, `PATCH_08_README.md`.

VERIFIED: baseline snapshots `paper/tables/baselines1_run_output.txt` and `baselines2_run_output.txt` match the remote baseline Git blob hashes `47377efcef6eb97de9aa1ac69dfe6b2afdc414ac` and `61578402c6fb459392a890144e8d441664526dc7`, respectively. New `scripts/audit_p12b_baselines.py` pins their SHA-256, verifies 36 Baselines I and 20 Baselines II result CSV hashes and their sidecar status/digest, split, catalogue and recorded source hashes. Held-out CSVs are hashed only, never parsed. The P12a integrity audit is separate and unchanged. Historical Baselines II sidecars record a dirty working tree; the recorded file hashes match the reconstructed files, not proof of clean historical provenance. Historical JSON cost ledgers and sidecars lack independent original seals. The new audit verifies their consistency and records observed digests, not authentication or P2 eligibility.

VERIFIED: cost ledger from `results/baselines2/mlp_labels.json`, `mlp_tune.csv` (V counters only) and `run_summary.json` (cost fields only):

| Item | Checker calls/count |
|---|---:|
| Nominal RL training budget | 200000 |
| MLP feasible labels | 2197 |
| Infeasible train contexts skipped | 401 |
| Full enumeration: (2197+401)*91 | 236418 |
| Ordered scan: sum(rank+1) + 401*91 | 163382 |
| V tuning calls (verification and repair; recorded counters) | 81722 |
| Full-enumeration label + tuning | 318140 |
| Ordered-scan label + tuning | 245104 |

The 2197*91=199927 nominal calculation excludes skipped rows and is not the measured full-enumeration label-generation cost. Ordered scan is the alternative certified label costing, not the measured full-enumeration computation. Tuning is a separate one-off cost; do not compare the MLP total to RL training alone and call them matched. `docs/p8_plan.md` expressly defers the P2 match convention to P12b. Do not silently set `matched_calls_verified=true` on existing data or rerun/relabel a baseline without approval. P2 nominal budget interpretation versus strict actual matching requires an explicit project-lead decision. An existing approximate-budget comparison must be named as such; any change to the primary hypothesis or to the MLP training label protocol needs a dated amendment before RL held-out evaluation. No new comparator is adopted here.

## Proposed final scientific choices (NOT approved)

| Decision | Proposed treatment / rationale |
|---|---|
| R-C | Accept or revise the existing pending constants 1.0, 0.01, 100 episodes and terminal-only penalty interpretation. No extra R-C tuning/pilot. The earlier `p12b_plan.md` language about unimplemented R-C is historical, and `c=max(0,u)` is correct only when u denotes overrun; governing candidate uses `max(0,max utilisation-1)` as specified in A1/A5. |
| P1 and P4 population | T1 primary; T2–T5 descriptive. Specify reference-feasible cohort for P1 and predeclared reference diversity opportunity cohort for P4; no outcome-based filtering. |
| P2 matched calls | Keep historical baseline intact. Recommend disclosing both label costings; if strict match is required, propose a separately approved capped full-enumeration label generation protocol before any rerun. Do not call present evidence exactly matched. A nominal-budget interpretation is a scientific choice requiring explicit acceptance, not a software fix. |
| Undefined gaps/costs | Keep failures in denominators; descriptive conditional gaps and failure counts; retain current conservative candidate behavior (no confirmatory family claim if any primary metric is undefined), unless amended. |
| V ranking | At 200k aggregate ten seed summaries: verified feasibility, then mean repaired gap, then measured calls. Recommend actual measured calls for V tie-break and P1 (literal §11), with steps+repair for F1 N* per A5, and both reported; confirm this reading before freeze. Exact tie: propose fixed registered entry order `f0_r1, f1_r1, f2_r3, f1_rc`; current code blocks ties pending approval. |
| P4 | Original F2 vs F1-R1, K=50; R-C exploratory. Predefine opportunity from exact reference (propose at least 3 near-optimal sections, consistent with RQ5); fix V-only temperature grid, selection criterion, RNG and sample/checker accounting before held-out evaluation. Distinct near-optimal and depth-separated counts separately, with the latter's eligibility/definition fixed before release. |
| N* | Measured costs; A5 per-deployed-policy cost including own pilots/tuning, with all-ten-seed and selection-cost sensitivity; both actual calls and registered F1 steps+repair; comparator quality eligibility and T1/T2/T3 separately; account for full-V checkpoint evaluations and R-C inherited pilot/tuning explicitly. No claim from arithmetic alone. |

These proposals do not edit `docs/spec.md`, candidate amendment or configurations. Approval is required for substantive interpretation and any amendment. No held-out result rows informed them.

## Finite release checklist (pending; not authorization)

1. Review the decision register (especially P2 and R-C), agree on fixed statistical definitions, and record a dated approval/amendment. Preserve the existing primary family and explain any approved deviation.
2. Implement the authorized statistical/production evidence adapters: explicit V selection and independent run/config/log seals, actual held-out checkpoint evaluator, conventional baseline joins, P2 cost provenance, P4 sampling and V temperature selection, N* measured ledger and sensitivity. No fixture booleans stand in for provenance.
3. Implement an approved release mechanism for the 40-run matrix with exact config hashes, isolated output roots, no overwrite/resume unless specified, actual budget and checkpoint accounting, clean source/version and catalogue/split identity. Patch 08 guard remains in effect; do not bypass it via direct Python.
4. Exercise synthetic integration including incomplete runs and changed provenance. Re-run the full release regression on Ubuntu with appropriate prior approval for the heavy test workload, then both integrity audits. Record versions and results. Freeze/tag only with explicit approval; P13 authorization remains separate.
5. P13: run V-only training/checkpoint evaluation, freeze the selected policy/configuration on V before accessing held-out RL outcomes, then authorized held-out evaluation and registered analysis. Report negative results without rescue runs. Complete Stage 2 per existing P14–P16 engineering gates and original proposal, not omitted from Paper 1.

## Verification

VERIFIED on a reconstructed post-Patch-08 working copy: `python -m pytest -q tests/test_audit_p12b_baselines.py tests/test_audit_p12b_freeze.py` — 12 passed (0.41 s); both read-only audits PASS (56 baseline CSVs; 11 split seals, 40 candidate configs, 45 P12a source runs, 180 sealed artifacts). No existing source, checker, physics, objective, splits, configs, thresholds or results modified. No full regression or production execution. P2 interpretation and actual release workflow still pending; baseline audit PASS is not a freeze, training authorization or confirmation of P2 matched calls.
