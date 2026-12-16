# P1-HSS cumulative Patch 04 — P12b candidate training guard

This patch includes all source/data fixes from Patches 01–03 and adds a P12b CLI safety guard in `src/ub_rl/harness.py`, plus `tests/test_p12b_freeze_cli_gate.py`.

## Purpose

A P12b candidate in `configs/p12b/` with `provisional=true` cannot be launched through `python -m ub_rl.harness`. It is rejected before accessing training contexts or creating a run directory. Other configuration directories and direct in-memory toy tests are unaffected. This is a safety boundary, NOT P12b approval or a change to a registered scientific criterion.

The guard does not approve training when `provisional=false`. Before any real P13 run, the frozen amendment, release config hashes and P13 authorization must be recorded.

## Apply

From the Ubuntu repository root (after backing up anything you intend to preserve):

    tar -xzf "$HOME/Downloads/P1-HSS_P12b_Cumulative_Patch_04.tar.gz"

## Verify

    conda activate rl_env
    python -m pytest -q tests/test_p12b_freeze_cli_gate.py tests/test_harness.py tests/test_f1_rc_integration.py
    python scripts/audit_p12b_freeze.py
    git diff --check

Do not rerun the 41-minute full suite solely for this CLI guard unless required for your formal release record; the full suite was already run after Patch 02 on Ubuntu. Keep the repository's previous uncommitted work intact. No P13 training is authorized by this patch.

## Evidence

On an isolated working copy: 44 focused integration/harness/audit tests passed; a second 33-test focused collection passed with one PyTorch tensor-to-scalar warning; freeze integrity returned PASS (11 split seals, 40 configurations, 45 source runs, 180 artifact seals). The latest full regression result was user-reported: 379 passed, 1 skipped, 1 xfailed on Ubuntu after Patch 02, before this CLI modification.
