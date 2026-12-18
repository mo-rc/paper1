# Patch 10 · P12b release candidate and scientific review

18 December 2026. Target branch review. Required base 8c1690220dfd3719bcfad8179f7959917c978d12. This is a development milestone. It creates no key, tag, signed production order, real training run or held-out policy result.

## Review sequence

1. Read docs/p12b_decisions_20261218.md. Record adoption or revision of the proposal in the governing specification before any real run. In particular, P2 remains unavailable. The change to missing-slot handling needs explicit adoption. Retain the registered claim thresholds.
2. Run the four read-only checks below where the original ignored data are installed. The cost audit also requires the original P9 V file and metadata. Compare the output to the archived reports. Verify the complete regression and any exceptions on the final source revision.
3. Review the proposed signing arrangement. The reviewer keeps the private key outside the repository. Track only the independently verified public key at docs/p13-reviewer.pem if this arrangement is adopted. Document key custody and expected fingerprint. An unsigned local Git tag alone cannot authorize an experiment.
4. Only after the scientific and release checks pass, record the amended specification and the final approvals. Synchronize and verify the actual commit on review. The proposed annotated tag is p12b-freeze. The release guard requires that exact tag on HEAD and ancestry from the Patch 09 baseline.
5. The later training order is separate from the freeze. Validation requires another signed order tied to the complete training manifest. Held-out access requires a third order bound to both the training manifest and the locked V report. No permission is implied by installing this package.

    python scripts/audit_p12b_freeze.py
    python scripts/audit_p12b_baselines.py
    python scripts/audit_p12b_costs.py
    python scripts/audit_p14_domain.py

## Implementation map

| Path under src/ub_rl | Purpose |
|---|---|
| harness.py | Saves an inference-only weight file beside the full checkpoint for non-provisional 200k runs. Leaves the normal CLI guard intact. |
| p12b_protocol.py | Fixed ranking order, common V temperature and historical P2 evidence policy. |
| p12b_confirmatory.py | Original synthetic mode plus the proposed missing-slot convention, primary T1 restriction and stricter ID checks. |
| p12b_release.py | Separate gated train, validate and heldout phases. All outputs live outside the repository until archival. |
| p12b_results.py | Aligns the audited conventional results and policy records by split, seed and ID, then writes analyses, by-seed CSV, cost CSV and a feasibility SVG. |
| p12b_archive.py | Verifies the phase records and sampling ledger, rechecks the selected temperature and copies publication summaries with per-file provenance into ignored results/p13. |

No changes to historical baseline code or data. The older synthetic adapters are retained for tests. The dedicated release path must be used for real evidence. An analysis input flag in a synthetic fixture cannot establish an actual match.

## Future operating contract

The reviewed command interface is python -m ub_rl.p12b_release with positional phase, order file and a new external destination. The module must resolve to the checked-out src directory. There is no resume mode, seed override, configuration override or per-entry production launch. Require single-thread BLAS settings before launch and the full registered data installation. Budget storage for four entries, ten seeds, three checkpoints and both full and inference-only artifacts. Training spends 8 million calls plus counted validation. The synthetic timing is unsuitable for projecting production runtime.

The exact order bytes come from encode(order_record(phase, destination, evidence, source(), configurations())). This uses sorted JSON keys, ordinary Python JSON separators and no trailing newline. The external reviewer signs these bytes with an OpenSSL SHA-256 compatible key. Supply the detached signature alongside the order by appending .sig to its path. No signing material is provided. Bind the destination to its resolved absolute path. Preserve the originals and the final receipt digest independently.

| Phase | Additional inputs | Signed evidence |
|---|---|---|
| train | None | JSON null |
| validate | --runs pointing to completed training directory | Object with runs equal to SHA-256 of runs.json |
| heldout | --runs and --selection pointing to selection.json in the completed validation directory | Same runs plus selection equal to SHA-256 of selection.json |

In each case retain approved.json, approved.sig, order.json, complete.json and the complete output tree. A missing completion record or a failure record prohibits reuse. Do not retry under a new seed, remove a failure marker or reconstruct a missing output. An interrupted or failed run requires review. A local signature checks evidence within the reviewed checkout. It cannot provide an external immutable registry, protect a compromised host or detect deletion of a previous output tree. Keep an independent order and attempt ledger.

Use python -m ub_rl.p12b_archive with the three directory paths in phase order and the independently recorded SHA-256 of the completed held-out receipt as the fourth argument. Publication summaries are copied under results/p13/<receipt digest>. Keep the full raw files externally. designs.csv is the ID-bound held-out record. Intermediate eval_details files use positional IDs. No unpickling of full replay checkpoints is required for inference.

## Evidence still required

- A dated acceptance of the scientific choices and an authenticated frozen revision. The current matrix remains provisional. Confirm the full 40-entry normalized digest mapping before signing.
- A clean release-host rehearsal of the complete phase chain, independent evidence custody, real output capacity and process interruption handling. Synthetic tests check the separate pieces, including a temporary test signature, without a production key or tag.
- P12a historical timings are incomplete. Do not claim elapsed-time break-even. Preserve the dirty-tree and historical seal qualifications in the verification record.
- Check independent engineering evidence for A4 before P14b advances. The domain inventory implements a count under the proposal only. No Stage 2 solver, optimum or safety conclusion is released.
