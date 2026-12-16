# Post-Patch-04 audit — 2026-12-16

Status: initial scientific/technical audit; candidate Patch 05 only addresses the reproduced R-C lifecycle defect. P12b remains pending; P13 prohibited until approved freeze. No real test-policy outputs accessed and no production training run.

## Source and evidence
- VERIFIED: archive HEAD e4f67dcf05bb9a865bb004ce7bf1b9241f5d51c1, branch review, origin https://github.com/mo-rc/paper1.git (local metadata only; live remote not checked). Seven tracked files modified before candidate patch; pre-existing untracked work preserved.
- VERIFIED: six focused suites, 53 passed before changes; new synthetic end-to-end test fails on original harness; seven focused suites, 64 passed after change, one existing warning. Audit seals 11/40/45/180 PASS before and after; whitespace check PASS. Full suite not rerun.
- READ: docs/proposal.md §§1–7, docs/spec.md §§9–12 and A5–A8, docs/patch_plan.md, docs/gate3_record.md, docs/p12b_plan.md, docs/p12b_freeze_amendment.md.

## Proposal alignment
| Requirement | Evidence/status |
|---|---|
| Verified Stage 1 Eurocode checker | READ: Gate 2 accepted and Gate 3 accepted, docs/patch_plan.md and docs/gate3_record.md; not independently re-verified in this audit. |
| Safety/generalization/quality | READ: pilots and tuning recorded; production evidence pending, analysis blockers below. |
| Strong baselines and efficiency | READ: heuristic saturation on V (796/796 feasible contexts exact, no false abstentions), docs/gate3_record.md. Quality-superiority claims on saturated sets prohibited; cost accounting and break-even still pending. |
| Diversity | READ: spec §9 K=50, reference-eligible contexts; helper exists but no integrated sampled-output workflow identified. |
| Welded I-section generative and hybrid design | READ: main contribution, proposal §3; A4 draft, P14–P18 pending. Controlled standards and engineer verification remain gates; A8 permits parallel preparation only. |

## Freeze blockers and proposed resolution
1. VERIFIED, corrected in candidate Patch 05: R-C environment mismatch. `harness.run` must use the agent's live R-C environment; evaluation remains separate. Regression reproduces actual construction pattern. No change to R1 or penalty formulation.
2. READ: `harness._evaluate` emits seven columns; `p12b_analysis.summarize_rows` needs reference and verified masses, feasibility, utilisation, abstention and wall time. Design an explicit provenance-checked adapter and evaluation-only recorder; independently account for analysis rechecks versus deployment calls. No real test-policy evaluation until freeze.
3. READ: `summarize_rows` divides raw and verified successes by all contexts, including impossible contexts. A7 D5/D6 use feasible contexts and A5 N* requires repaired feasibility 1.0; Gate 3 separately accounts for abstentions. Explicitly freeze P13 denominator conventions (report feasible-context success, output safety, all-context status and abstentions separately). Existing helper test expects 0.5 for one feasible success plus one correctly abstained impossible context; cannot silently use that for S1/N*. No denominator change made in this patch.
4. READ: `scripts/p12b_analyze.py` groups by split/entry/seed without checkpoint. Require checkpoint and context identity, reject duplicate/missing rows and inconsistent seed sets; S1/S2 currently accept arbitrary nonempty seed list. Enforce seeds 0–9 at production boundary.
5. READ: individual exact tests/bootstrap/Holm functions exist; CLI only summarizes. Implement synthetic-only integrated P1–P4 procedure, V selection rule, P3 mass-order GA, practical margins, paired context alignment and missing-output denominators, full family Holm. Freeze selection of checkpoint/config and cost accounting before test-policy evaluation. Diversity reference-eligibility and K=50 sampling must be explicit. Include N* versus each comparator, 10k threshold and wall-clock/call-cost scenarios. Do not alter registered criteria.
6. READ: Patch 04 CLI guard only protects provisional configs directly inside `configs/p12b`; not an authorization system. P13 release workflow must validate approved tag/config hashes and prevent accidental overwrite/resume. Do not release candidates now.
7. READ: `docs/p12b_plan.md` historical statement that R-C is not implemented is stale; document current implementation, proposed constants, terminal interpretation, and test evidence without rewriting historical approval records.
8. READ: `agent_rc.py` module header says unregistered although registered; proposed beta anneal value is in update steps, not checker calls; document distinction and accept amendment explicitly.

## Decisions and limitations
Candidate Patch 05 is deliberately narrow, separate from subsequent analysis changes. No approval inferred. No live remote verification, full regression, complete Stage 2 technical audit, controlled standards inspection, or formal freeze. Full proposal traceability remains ongoing. The next patch should address analysis contracts and synthetic integrated tests before P12b approval. Negative results remain valid; no rescue runs or changed objectives.
