P1-HSS Development Update 02 — 2026-12-15
Based on the uploaded Ubuntu repository (local HEAD e4f67dc), incorporating Patch 01.

Contents:
  scripts/prepare_p12b_freeze.py — P12b generator (now separates source tuning
    hyperparameters from deployed P13 hyperparameters in ledger; validates R-C
    source selection).
  paper/tables/p12b_frozen_configs.csv — regenerated candidate ledger, 40 rows.
  tests/test_prepare_p12b_freeze.py — two new regression tests.
  src/ub_rl/p12b_analysis.py and tests/test_p12b_analysis.py — carried forward
    from Development Update 01 (S1/S2/claim-gate fixes) so this archive is cumulative.

VERIFIED (isolated working copy): 54 focused tests passed in 5.63 sec.
VERIFIED: All 40 run JSON files byte-for-byte unchanged; ledger values and
   configuration hashes checked against actual candidate files.
No training, test-set evaluation, complete suite, commit, or freeze performed.

Application: extract files at the root of your Ubuntu paper1 repository after
making a backup. Changes are limited to the five files listed above. Do NOT
use git reset --hard or git clean; other local P12b files are uncommitted.

P12b freeze remains PENDING. This patch does not authorize P13 runs.
