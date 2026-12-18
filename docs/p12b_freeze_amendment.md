# Proposed P12b freeze amendment — 2026-11-28

**18 December 2026 review update.** See [candidate P12b decisions](p12b_decisions_20261218.md) and [implementation checklist](patch_history/PATCH_10_README.md). The historical MLP is unavailable for strict P2 inference. The new missing-metric rule awaits adoption. No freeze, experiment authorization or A4 approval is recorded here.

**Status: PENDING PROJECT-LEAD REVIEW; not frozen or approved.** Prepared from HEAD `e4f67dcf05bb9a865bb004ce7bf1b9241f5d51c1`. This document does not authorize P13, create a tag, run R-C, or expose test results.

## Work order

Amendment A8 permits P12b preparation and P13 planning to proceed independently of P14–P16. P12b review/freeze remains required before P13 execution. Stage 2 scope and engineering gates, Stage 1 physics, objective, splits/hashes, budgets, success criteria, S3–S6 and P5–P8 remain unchanged.

## Frozen candidates

- Entries: `f0_r1`, `f1_r1`, `f2_r3`; plus `f1_rc` because the recorded P12a trigger fired (`results/p12a/trigger.json`: `run_rc=true`, pilot feasibility below 0.99 for all three entries, selected F1 `tune/f1_r1/cfg01`, slot 1).
- Hyperparameters: selected A7 D5 slot-1 values from `results/p12a/manifest.json`. F1 uses `beta_anneal_steps=200000` for the P13 call budget (superseding its 3,000-step tuning value). R-C reuses the selected F1 hyperparameters.
- Run matrix: seeds 0–9 for each entry; `budget=200000`; checkpoints `[10000,50000,200000]`; `budget_includes_eval=false`; `eval_repair=true`; `eval_contexts="val"`.
- R-C proposal: `lambda_init=1.0`, `eta=0.01`, update every 100 completed episodes using mean accepted-design `c=max(0,max utilisation−1)` over that block. The environment returns R1 unchanged. The training terminal transition supplied to the n-step builder is `R1−lambda_at_episode_end*c`; multiplier update follows transition storage. An explicit accept immediately after reset uses the accepted section’s verified checker record. Record multiplier and mean-cost histories in the R-C agent checkpoint state. No new resume mechanism is included.
- The R-C run is conditional on the recorded trigger (currently true); no R-C-specific pilot or V-tuning is added. R2 and R-D remain unrun absent a later dated amendment.
- Existing A5/A7 analysis rules remain: repaired feasibility and mean gap at most 0.5 percentage points are the N* eligibility gate; N* is undefined as “no break-even” when conventional cost does not exceed learned cost. The P1–P4 family, exact tests, bootstrap, Holm correction and practical margins remain as registered in spec §§10–11.
- Candidate matrix and checksums: `configs/p12b/` and `paper/tables/p12b_frozen_configs.csv`. Inputs are the P12a manifest and trigger; the ledger records both source hashes. These artifacts are preparation records, not authorization to run.

## Review gates

Review the R-C interpretation, constants, selected slot, config matrix, analysis implementation and synthetic tests. Separately confirm the unchanged Stage 1 artifact seals. Only after explicit acceptance may P12b be formally frozen/tagged and P13 be considered. No real P13/test-set policy evaluation has occurred in this preparation.
