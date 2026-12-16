import csv

import numpy as np
import pytest

from ub_rl.p12b_analysis import (
    break_even_n, claim_gate, diversity_counts, exact_seed_permutation,
    exact_sign_flip, holm_adjust, nstar_claim_eligible,
    paired_context_bootstrap, safety_quality_criteria, seed_spread, summarize_rows,
    write_summary_artifacts,
)


def test_metric_denominators_gap_abstentions_utilisations_and_costs():
    rows = [
        {"raw_feasible": True, "verified_feasible": True, "reference_feasible": True,
         "verified_mass": 105, "reference_mass": 100, "exact_match": False,
         "max_utilisation": 0.9, "governing_check": "bending", "abstained": False,
         "calls": 3, "wall_seconds": 0.03, "u_shear": 0.4},
        {"raw_feasible": False, "verified_feasible": False, "reference_feasible": False,
         "verified_mass": None, "reference_mass": None, "exact_match": None,
         "max_utilisation": 1.2, "governing_check": "shear", "abstained": True,
         "calls": 2, "wall_seconds": 0.02, "u_shear": 1.2},
    ]
    s = summarize_rows(rows)
    assert s["verified_feasibility"] == 1.0
    assert s["all_context_verified_design_rate"] == 0.5
    assert s["all_context_success_rate"] == 1.0
    assert s["gap_pct_mean"] == pytest.approx(5.0)
    assert s["gap_denominator"] == 1
    assert s["abstention_precision"] == 1.0 and s["abstention_recall"] == 1.0
    assert s["utilisations_by_check"]["u_shear"]["mean"] == pytest.approx(0.4)
    assert s["governing_check_counts"] == {"bending": 1}
    assert s["mean_calls"] == pytest.approx(2.5)


def test_diversity_counts_only_distinct_feasible_near_optimal_sections():
    got = diversity_counts([[0, 1, 1, 2, 3]], [True, True, False, True],
                           [100, 104, 101, 120], [500, 550, 600, 600], 100)
    assert got == [{"distinct_feasible_within_tolerance": 2,
                    "distinct_depth_separated": 2}]


def test_nstar_claim_eligibility_and_no_break_even():
    assert nstar_claim_eligible(1.0, 0.5)
    assert not nstar_claim_eligible(0.99, 0.0)
    assert break_even_n(100, 5, 4) == {"n_star": 100.0, "status": "defined"}
    assert break_even_n(100, 4, 5)["status"] == "no_break_even"
    assert break_even_n(100, 5, 4, eligible=False)["status"] == "not_claim_eligible"


def test_registered_s1_s2_gates_only_apply_to_t1_t2():
    rows = [_seed_row(i, split='T1') for i in range(10)]
    assert safety_quality_criteria(rows, "T1", expected_context_ids=['a'])["s1_pass"] is True
    assert safety_quality_criteria(rows, "T1", expected_context_ids=['a'])["s2_pass"] is True
    assert safety_quality_criteria([dict(r, split='T2') for r in rows], "T2", expected_context_ids=['a'])["s2_pass"] is True
    assert safety_quality_criteria(rows, "T3")["applicable"] is False


def _seed_row(i, split='T1'):
    return dict(seed=i, split=split, entry='f0', checkpoint=200000, context_ids=['a'], n_contexts=1,
                raw_top1_feasibility=1., gap_pct_median=1., n_verified_missing_gap=0)


def test_incomplete_seeds_or_contexts_cannot_pass():
    rows = [_seed_row(i) for i in range(10)]
    for bad in (rows[:-1], rows[:-1] + [rows[0]], [dict(r, context_ids=['b']) for r in rows],
                rows[:-1] + [dict(rows[-1], checkpoint=10000)]):
        got = safety_quality_criteria(bad, 'T1', expected_context_ids=['a'])
        assert not got['complete'] and not got['s1_pass'] and not got['s2_pass']
    assert not safety_quality_criteria(rows, 'T1')['complete']


def test_bootstrap_is_paired_averaged_over_seeds_and_deterministic():
    x = np.asarray([[1, 2, 3], [3, 4, 5]], dtype=float)
    a = paired_context_bootstrap(x, resamples=1000, seed=7)
    assert a == paired_context_bootstrap(x, resamples=1000, seed=7)
    assert a["mean_difference"] == 3.0 and a["resamples"] == 1000
    assert a["ci95_low"] <= 3.0 <= a["ci95_high"]


def test_exact_seed_tests_and_holm_adjustment():
    assert exact_sign_flip([1] * 10) == pytest.approx(2 / 1024)
    assert exact_seed_permutation([1] * 10, [0] * 10) == pytest.approx(2 / 184756)
    assert holm_adjust([0.01, 0.04, 0.03, 0.002]) == pytest.approx([0.03, 0.06, 0.06, 0.008])
    assert claim_gate(0.03, 1.1, 3.0, 2.0, 1.0)
    assert not claim_gate(0.03, -0.1, 3.0, 2.0, 1.0)
    assert not claim_gate(0.03, -3.0, -1.1, -2.0, 1.0)


def test_seed_spread_and_deterministic_csv_svg(tmp_path):
    assert seed_spread([{"gap_pct_mean": 1}, {"gap_pct_mean": 3}], "gap_pct_mean")["sd"] == pytest.approx(2 ** 0.5)
    rows = [{"split": "T1", "entry": "f1", "seed": 1, "verified_feasibility": 0.8},
            {"split": "T1", "entry": "f0", "seed": 0, "verified_feasibility": 0.9}]
    paths = write_summary_artifacts(rows, tmp_path)
    first = [p.read_bytes() for p in paths]
    write_summary_artifacts(rows, tmp_path)
    assert first == [p.read_bytes() for p in paths]
    with open(paths[0], newline="") as f:
        parsed = list(csv.DictReader(f))
    assert [r["entry"] for r in parsed] == ["f0", "f1"]
    assert b"<svg" in paths[1].read_bytes()


def test_s2_does_not_pass_when_a_seed_gap_is_missing():
    seed_rows = [_seed_row(i) for i in range(10)]
    seed_rows[-1]['gap_pct_median'] = None
    result = safety_quality_criteria(seed_rows, "T1", expected_context_ids=['a'])
    assert result["s1_pass"] is True
    assert result["s2_median_seed_gap_pct"] is None
    assert result["s2_pass"] is False
    assert not safety_quality_criteria([], "T1")["s1_pass"]


def test_claim_gate_rejects_opposite_direction_confidence_interval():
    # A positive sample mean alone cannot rescue a negative-direction interval.
    assert not claim_gate(0.001, -3.0, -1.0, 2.0, 1.0)
    assert claim_gate(0.001, 0.1, 4.0, 2.0, 1.0)


def test_missing_reference_label_and_duplicate_contexts_are_rejected():
    row = dict(context_id='a', raw_feasible=True, verified_feasible=True,
               reference_feasible=True, verified_mass=100, reference_mass=100, abstained=False)
    with pytest.raises(ValueError, match='required Boolean'):
        summarize_rows([dict(row, reference_feasible=None)])
    with pytest.raises(ValueError, match='duplicate'):
        summarize_rows([row, row])
    assert summarize_rows([row])['exact_match_rate'] is None
