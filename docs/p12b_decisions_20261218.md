# P12b decision record and independent review

**18 December 2026 · Candidate amendment for review · No freeze or P13 authorization**

Baseline **8c1690220dfd3719bcfad8179f7959917c978d12** on review. This document proposes operational choices before any held-out policy evaluation. The approved specification governs until adoption. No change to a checker, action space, objective, context, historical result, budget or success threshold is proposed. All numbers below describe earlier evidence, offline arithmetic or synthetic tests.

## Executive decision

Keep Paper 1 as one staged comparison. Its most informative question is how much useful work the learned policy performs before the deterministic checker and repair take over. On V, the heuristic already found the exact optimum in all 796 feasible cases. A perfect repaired design can follow a useless first proposal. Every result table should pair raw proposals with verified outcomes, cost and abstention.

**Do not freeze yet.** The protocol below preserves the historical MLP, leaves strict P2 unavailable and avoids any unapproved comparator run. Accept the inferential amendment explicitly before using the proposed partial-family procedure. The signed release route needs a reviewed identity and a real freeze commit. A4 is independently blocked.

## A–J assessment

| Area | Disposition | Finding and evidence |
|---|---|---|
| A. Motivation | Retain | READ — docs/proposal.md §§1–4. Measure when a learned solver can amortize repeated design effort. A negative result is publishable if it identifies the conditions that remove the benefit. |
| B. Methods | Improve | READ — docs/spec.md §§8–11. The exact Stage 1 reference and fixed baseline budgets make regret observable. Report the whole feasible population and distinguish conditional performance from coverage. |
| C. Architecture | Retain | READ — src/ub_rl/harness.py, p12b_eval.py and p12b_release.py. A counted checker serves the rollout and repair. Keep enumeration out of the policy. Only join row IDs and optima offline. |
| D. Structural model | Block pending evidence | READ — docs/verification_record.md, docs/a4_proposal.md, docs/p14_plan.md. The rolled-section evidence cannot validate welded stability or supports. Keep P14a partial. |
| E. RL | Reconsider | READ — docs/verification_record.md, P12a D5. F2 slot 1 always selected index zero and achieved 0% raw feasibility on the feasible V cohort. Offline repair obtained 0% gap. Attribute that gain to the scan. Preserve D5 and show this failure mode. |
| F. Status | Verify | VERIFIED — scripts/audit_p12b_freeze.py and scripts/audit_p12b_baselines.py. 11 split seals, 40 candidate configs, 45 P12a runs, 180 sealed artifacts and 56 conventional result CSVs passed. Baselines II reports a dirty historical tree. P12a pilot provenance has the recorded working-tree correction. |
| G. Decisions | Correct | VERIFIED — scripts/audit_p12b_costs.py. The label-count proxy omitted 401 unsuccessful enumerations. Keep the P2 slot and prohibit a matched-cost claim. |
| H. Reviewer risk | Improve | V reuses data for tuning, selection and temperature. Seed tests condition on the V-selected configuration and do not simulate selection uncertainty. Report all four entries. Avoid a general superiority claim. |
| I. Roadmap | Retain | READ — docs/spec.md A8. Complete P12b, separately authorize P13, continue A4 evidence work, then independent P15 validation before Stage 2 optimization. Do not remove Stage 2 from the registered paper by default. |
| J. Immediate work | Verify | Review the amendment, key custody, artifact sidecars, P13 resource envelope and manuscript reporting before tagging. Reconcile P14b assumptions against controlled project copies. |

## Governing record

READ — docs/spec.md and docs/patch_plan.md. A1 establishes the two-stage paper. A2 controls the seven-variable context distribution, including T5. A3 fixes 13 F1 moves. A4 remains a draft. A5 trims methods and sets the conditional multiplier, deployment costs and quality gate. A6 selects the mass-order GA. A7 controls pilots, tuning and trigger only. A8 permits independent scheduling. Patches 05–09 corrected R-C environment ownership, recorded counted evaluations, built the offline tests, blocked provisional launches and audited the historical comparator evidence. This proposal keeps those controls.

## Selection and R-C

Use all 40 entry–seed pairs, 0–9 per entry. Only the provisional marker changes in memory on the dedicated candidate release path. Preserve the A7 selected slot 1 settings and the F1 anneal length of 200,000. Each run spends 200,000 training calls. Record validation separately at 10,000, 50,000 and 200,000. Require all 120 V checkpoints with their actual training counts, config, model, log and sidecar identities.

At the final checkpoint alone, sort by descending average seed-level repaired feasibility on reference-feasible V, then ascending average seed-level conditional repaired gap, then ascending measured calls including repair on that same reference cohort. Each seed has equal weight. Missing gap on a verified design invalidates the record. A seed with no successful outputs makes its entry's gap undefined and ranks behind finite gaps at equal feasibility. Stop if every entry has zero feasibility. Resolve exact equality without rounding by F0-R1, F1-R1, F2-R3, F1-RC. Never use held-out outcomes for this ranking.

READ — results/p12a/trigger.json and src/ub_rl/agent_rc.py. No pilot entry cleared 0.99 in every seed. Retain the selected F1-R1 hyperparameters for R-C. Start λ at 1.0, use η = 0.01 and update after each 100 completed episodes. On the accepted section, c = max(0, max utilisation − 1). Read the verified accepted section even on immediate acceptance. Keep environment R1 intact. Supply R1 − λc only to the terminal replay transition using the pre-update multiplier. Store the transition before λ ← max(0, λ + η mean(c)). Do not relabel old replay or tune R-C. This is a penalty on utilisation overrun. It cannot certify feasibility or replace the depth check.

## Primary family and missing data

All primary comparisons use T1 at 200,000 calls. Run all four final entries on T1–T5 for full reporting. The two early checkpoints are V diagnostics. All other held-out contrasts are exploratory. Use independent context IDs, exactly ten seeds per stochastic method, and the same reference population on both sides. A missing row, duplicate, wrong source or incorrect method stops analysis.

| Slot | Population and comparison | Practical minimum |
|---|---|---|
| P1 | Reference-feasible T1. Selected RL versus heuristic. Actual end-to-end checker calls including verification and repair. Failed returns have undefined cost per verified design. | 20% of heuristic mean |
| P2 | Reference-feasible T1. Selected RL versus MLP(i), repaired mass gap. Historical MLP fails matching. Report descriptively. | 1 percentage point if ever eligible |
| P3 | Reference-feasible T1. Selected RL versus A6 mass-order GA, budget 20. Exclude budget 91. Repaired mass gap. | 1 percentage point |
| P4 | T1 contexts with at least three feasible sections within 5% of optimum. F2-R3 versus F1-R1 raw sampled distinct count. | 1 section |

Preserve abstentions, unsuccessful designs and infeasible contexts in their respective denominators. A correct abstention on a reference-infeasible task is a success for that task. An abstention on a feasible task is a failure. Never assign a zero gap to an absent design. Mean gap is descriptive among successes with explicit denominators. A missing primary paired metric renders that slot unavailable. This is particularly important for GA false abstentions. Never select only contexts where both sides succeeded. Reject unverified, code-unsafe, depth-invalid or out-of-range final designs.

**Proposed change from the previous candidate.** For Holm adjustment only, use 1 for an unavailable slot, keep family size four and print no raw or adjusted p-value or direction for that slot. This retains multiplicity protection for complete tests. P2 receives no seed test. Use the existing exact two-sided sign-flip for P1 and independent seed-mean permutation for stochastic comparisons. For the latter, equal seed numbers are identifiers and do not establish matched random draws. Bootstrap the seed-averaged paired context difference 10,000 times, seed zero. Require adjusted p < 0.05, a 95% interval wholly on the corresponding side of zero and the practical minimum. Positive differences favour the left method. Report losses equally. Legacy synthetic mode still suppresses the entire family on any missing metric. Without adoption, no partial-family inference is authorized.

S1 and S2 remain distinct. Require raw feasibility ≥0.99 in each seed on both T1 and T2. Use the median across seed medians of repaired gap with limits 2% and 3% respectively, with coverage alongside. Report saturation flags and enforce the specification's no-headroom qualification separately from the numerical tests.

## Matched-call assessment

VERIFIED — scripts/audit_p12b_costs.py reconciles the complete historical label ID sequence and all optimum indices to the sealed TRAIN enumeration. The additional output verification in the reference CSV is outside this convention for label acquisition.

| Alternative | Arithmetic | Decision |
|---|---:|---|
| Historic feasible-label target | (2,197 + 401) × 91 = 236,418 | Preserve for descriptive comparison. Acquisition alone exceeds 200,000 by 18.209%. |
| Ordered scan with certificates | 163,382 | Counterfactual. This was not the full-enumeration computation. |
| Strict cap on full enumerations | 2,197 contexts × 91 = 199,927 | 1,851 usable labels and 346 skips. The last 73 calls cannot certify another complete enumeration. |
| Historic MLP with tuning | 236,418 + 81,722 = 318,140 | Report the analogous RL ledger as well. A training-only comparison excludes development costs on both sides. |

A capped run would require a new label protocol, a new supervised fit and a separately registered tuning rule. It would answer a budget-cap question with different training data. Preserve historical results, decline that rerun for this candidate and record P2 as unavailable. The older cost example in src/ub_rl/mlp_baseline.py omits skips. Preserve its bytes because it is a sealed historical source.

## Diversity and cost

Before sampling, enumerate all 91 sections separately from policy calls and log that cost. On V there are **66 eligible contexts out of 796 feasible**, each with exactly three qualifying sections (VERIFIED — scripts/audit_p12b_costs.py and results/p9/p9_contexts_val.csv). The opportunity ceiling is therefore three on that V cohort. Report the full frequency distribution and the median count against the registered ≥3 criterion. Avoid generalizing this opportunity rate to T1.

For each eligible context and seed, take 50 fresh raw draws without repair. Repeated draws count toward 50. Count each distinct verified section at most once. F2 uses joint series/variant probability. F1 uses softmax over Q at each action with temperatures 0.05, 0.1, 0.25, 0.5, 1 and 2. Choose one temperature maximizing total distinct near-optimal counts over all V seed–context pairs, breaking ties by lower temperature. Stop if V has no opportunities. Derive streams from the first eight SHA-256 bytes of the JSON array of split, context ID, entry and seed, interpreted big-endian by NumPy default_rng. Reuse the same stream seed across temperatures. Log draws and calls. Depth-separated count includes each qualifying section with at least one other qualifying section ≥50 mm away. Report this secondary count where the reference offers such a pair, separately from P4. A zero-opportunity T1 leaves P4 unavailable.

For each seed and T1, T2 and T3 separately, N* = T / (c_conventional − c_learned) only with positive savings. Require unit repaired feasibility and mean gap ≤0.5 percentage points for both methods. Show both measured calls and A5 F1 moves plus repair. Actual calls include the initial trial, whereas a cached move need not cost a new call. Only a finite N* <10,000 against the heuristic at matched quality is a candidate efficiency success. Report seed spread and both cost definitions. Keep conclusions conditional on the measurement convention.

VERIFIED — the shared pilot plus tuning costs are 33,000 + 36,000 for F0 and F2, and 31,769 + 29,203 for F1. Charge inherited F1 development to R-C. Include the run's actual training and checkpoint evaluation totals. Show one deployed run, ten runs with shared development counted once and all 40 runs with all historical development counted once. Report diversity selection and reference costs separately. The training shares exclude diversity work for a deployed greedy design. Never substitute benchmark extrapolations for missing P12a wall times. Record elapsed run and per-design times, but suppress time-based N* without the complete ledger.

**Validation-only lower bound.** The heuristic spent 7,716 calls including verification on 796 feasible V tasks, averaging 9.6935. Even granting free inference and ignoring all development costs, 200,000 / 9.6935 ≈ 20,632 tasks. This exceeds the registered 10,000 threshold on V. The historical 14.193 is a different quantity, mean search calls across all 1,000 V tasks. Preserve both denominators. Do not infer held-out performance or change the registered threshold.

## Stage 2 independent gate

VERIFIED — scripts/audit_p14_domain.py reproduces the proposed domain by squaring positive ratios and comparing integer products. Of 710,325 geometric designs, 143,482 are Class 4. Of the 566,843 Class 1–3 designs, 112,130 fall outside the proposed unstiffened domain at assumed η = 1, leaving 454,713. The exclusions describe model coverage. No physical infeasibility or code compliance follows from this calculation.

READ — docs/a4_proposal.md and docs/p14_plan.md. Before adopting A4, resolve applicable controlled standards and National Annexes, support details, bearing length, load introduction, shear-buckling applicability, same-station bending and shear including Class 3, and an independently validated critical moment model for lateral-torsional buckling. Keep the strict geometric boundary visible. Preserve unsupported, geometrically invalid and verified infeasible as separate outcomes. Require independent worked cases and P15 sign-off before any feasibility search or Stage 2 training. No professional certification is supplied here.

### 2026-12-19 proposed clarification of depth reporting

Keep the P4 distinct count, eligibility, temperature selection and inference unchanged. Report two descriptive counts for each set of 50 raw draws. Use distinct feasible sections within 5% of the optimum for both. Apply the same definitions to the complete reference set to determine opportunities before sampling.

* P12b `depth_separated` counts sections with at least one other section in the set at least 50 mm away in depth. Both endpoints count. Report `median_depth_count` over P4 contexts with reference count ≥2 and give `depth_eligible`.
* P9-compatible `depth_offset_from_optimum` counts sections at least 50 mm from the lightest feasible reference section, breaking mass ties by lowest catalogue index. The optimum need not be sampled. Report `median_depth_offset_from_optimum` over P4 contexts with reference offset count ≥1 and give `optimum_offset_eligible`.

Include sampled zeros on eligible contexts. Leave the median undefined for an empty denominator. For example, with optimum depth 500 mm and two other qualifying depths of 550 and 555 mm, the reference counts are 3 and 2. Drawing only the latter two yields 0 and 2. Neither measure counts pairs. This proposal adds no hypothesis test or production authorization.

### 2026-12-19 historical P2 reporting decision for the candidate protocol

The audit now explicitly reports P2 as unavailable for matched-cost inference. The signed difference is full enumeration minus nominal RL training, or +36,418 calls. Keep the 81,722 MLP tuning calls separate from this difference. The P2 result carries the counts used to reach this decision. A passing integrity audit cannot establish a match.

Keep the historical MLP and report descriptive estimates when defined. Preserve the four-slot Holm proposal above with no P2 test, adjusted value or direction. This records the accounting decision only. Approval of the amendment and production release remain separate.

### 2026-12-19 candidate statistical implementation review

Apply §11 and A6 using the T1 populations above. Preserve the proposed four-slot Holm treatment of unavailable outcomes. The historical workflow records the family size, bootstrap seed, test type and arrangement count where applicable. P1 uses 1,024 sign assignments. P3 and P4 use 184,756 partitions each when defined. The sign-flip test assumes symmetry of the independent seed differences under its null. Permutation inference assumes exchangeability under its null. Record any violations for review before drawing conclusions.

The paired percentile interval resamples contexts after averaging over seeds. It describes context variation conditional on the fitted policies. The seed tests address a separate source of variation. A direction requires an adjusted p strictly below 0.05, an interval strictly on the same side of zero as the estimated mean, and an effect at least as large as the practical minimum. A failure to clear these criteria does not establish equivalence.

For P1 repeat the deterministic heuristic total across the ten seeds. Compare five times the absolute difference in totals with that repeated total. For P4 compare the absolute count difference in totals with the number of seed–context observations. These integer comparisons preserve equality at the inclusive thresholds. P3 retains the one-percentage-point gap threshold. This clarification leaves the amendment pending and authorizes no runs.
