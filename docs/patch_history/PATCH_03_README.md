# P1-HSS cumulative Patch 03 — P12b freeze audit

Contains cumulative Patch 02 changes (P12b analysis/config ledger) and two new files:
`scripts/audit_p12b_freeze.py`, `tests/test_audit_p12b_freeze.py`.

All input/code files from earlier patches are included except for the no-longer-needed Patch 02 top-level README (the project `README.txt` is included unchanged).

This patch **does not** approve/freeze P12b, authorize P13 or modify registered science. The audit hashes frozen split files without interpreting their contents and verifies existing P12a sealed artifacts.

Apply at the repository root: `tar -xzf ~/Downloads/P1-HSS_P12b_Freeze_Audit_Patch_03.tar.gz`.
Then: `conda activate rl_env && python scripts/audit_p12b_freeze.py`.
Focused synthetic tests: `python -m pytest -q tests/test_audit_p12b_freeze.py`.
Do **not** rerun the 41-minute suite solely because of this new read-only script.
