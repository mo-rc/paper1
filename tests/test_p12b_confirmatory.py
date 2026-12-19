import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from ub_rl.p12b_confirmatory import (select_on_validation, confirmatory_family,
                                     diversity_from_records, amortization)

IDS = ['a', 'b', 'c']


def validation():
    return [dict(entry=e, split='V', checkpoint=200000, seed=s, context_ids=IDS,
                 n_verified_missing_gap=0, verified_feasibility=f, gap_pct_mean=1.,
                 mean_calls_feasible_contexts=2.)
            for e,f in [('f1_r1',1.),('f2_r3',.9)] for s in range(10)]


def records(value, deterministic=False):
    return [dict(seed=s, context_id=i, value=value) for s in ([None] if deterministic else range(10)) for i in IDS]


def family():
    return {p:dict(left=l,right=r,split='T1',checkpoint=200000,left_rows=records(a),
                   right_rows=records(b,p=='P1'),comparator_budget=20,
                   matched_calls_verified=True,samples_per_context=50)
            for p,l,r,a,b in [('P1','f1_r1','heuristic_iteration',2,10),
                               ('P2','f1_r1','mlp_i',1,4),('P3','f1_r1','mass_order_ga',5,1),
                               ('P4','f2_r3','f1_r1',4,2)]}


def run(c):
    return confirmatory_family(c, selected_entry='f1_r1', expected_ids={p:IDS for p in c})


def test_validation_selection_and_tie():
    v=validation()
    assert select_on_validation(v,expected_ids=IDS,entries=['f1_r1','f2_r3'])['selected_entry']=='f1_r1'
    for r in v: r['verified_feasibility']=1.
    assert select_on_validation(v,expected_ids=IDS,entries=['f1_r1','f2_r3'])['selected_entry'] is None
    with pytest.raises(ValueError): select_on_validation(v[:-1],expected_ids=IDS,entries=['f1_r1','f2_r3'])


def test_full_family_both_directions():
    r=run(family())
    assert [x['candidate_direction'] for x in r]==['left_better','left_better','right_better','left_better']
    assert r[0]['p_raw']==2/1024
    assert r[1]['p_raw']==pytest.approx(2/184756)
    assert [x['arrangements'] for x in r] == [1024, 184756, 184756, 184756]
    assert all(x['p_holm']<.05 and x['resamples']==10000 for x in r)


def test_missing_metric_blocks_entire_family():
    c=family(); c['P2']['left_rows'][0]['value']=None
    r=run(c)
    assert all(x['p_holm'] is None and x['candidate_direction'] is None for x in r)
    assert r[1]['missing_left']==1


@pytest.mark.parametrize('kind',['duplicate','incomplete','wrong_ga','wrong_budget','unmatched','wrong_k'])
def test_invalid_designs(kind):
    c=family()
    if kind=='duplicate': c['P1']['left_rows'].append(c['P1']['left_rows'][0])
    elif kind=='incomplete': c['P1']['left_rows'].pop()
    elif kind=='wrong_ga': c['P3']['right']='de'
    elif kind=='wrong_budget': c['P3']['comparator_budget']=91
    elif kind=='unmatched': c['P2']['matched_calls_verified']=False
    else: c['P4']['samples_per_context']=49
    with pytest.raises(ValueError): run(c)


def test_diversity_opportunity_and_duplicates():
    ref={i:dict(feasible=i!=4,mass=m,depth_mm=d) for i,(m,d) in enumerate([(100,200),(104,250),(105,220),(110,300),(99,400)])}
    r=diversity_from_records([0,1,4,3,2]*10,ref)
    assert r==dict(distinct=3,depth_separated=2,reference_distinct=3,reference_depth_separated=2,
                   depth_offset_from_optimum=1,reference_depth_offset_from_optimum=1)
    with pytest.raises(ValueError): diversity_from_records([0]*49,ref)


def test_amortization_separate_units_and_gate():
    components={k:dict(calls=100,seconds=10) for k in ['training','pilot','tuning','labels']}
    learned=dict(calls=2,seconds=1)
    conventional={k:dict(calls=10,seconds=5) for k in ['enumeration','ordered_scan','heuristic_iteration']}
    conventional['ordered_scan']['calls']=2
    r=amortization(components,learned,conventional,feasibility=1,mean_gap_pct=.5)
    assert len(r)==6
    assert next(x for x in r if x['unit']=='calls' and x['comparator']=='heuristic_iteration')['n_star']==50
    assert next(x for x in r if x['unit']=='calls' and x['comparator']=='ordered_scan')['status']=='no_break_even'
    assert all(x['n_star'] is None for x in amortization(components,learned,conventional,feasibility=.99,mean_gap_pct=.5))


def test_cli_synthetic_only_and_digest(tmp_path):
    root=Path(__file__).resolve().parents[1]
    b=dict(purpose='synthetic',validation=validation(),validation_ids=IDS,entries=['f1_r1','f2_r3'],comparisons=family(),comparison_ids={p:IDS for p in family()})
    file=tmp_path/'bundle.json'; out=tmp_path/'out'
    def invoke(digest):
        return subprocess.run([sys.executable,str(root/'scripts/p12b_confirmatory.py'),str(file),'--sha256',digest,'--outdir',str(out)],env=dict(os.environ,PYTHONPATH=str(root/'src')),capture_output=True,text=True)
    file.write_text(json.dumps(b)); assert invoke('bad').returncode!=0
    b['purpose']='production'; file.write_text(json.dumps(b)); assert invoke(hashlib.sha256(file.read_bytes()).hexdigest()).returncode!=0
    b['purpose']='synthetic'; file.write_text(json.dumps(b)); result=invoke(hashlib.sha256(file.read_bytes()).hexdigest())
    assert result.returncode==0,result.stderr
    assert json.loads((out/'confirmatory.json').read_text())['status']=='synthetic_candidate_not_publication_evidence'


def test_bootstrap_batch_matches_original_rng_stream():
    import numpy as np
    from ub_rl.p12b_analysis import paired_context_bootstrap
    values = np.random.default_rng(20).normal(size=(10, 1500))
    per_context = values.mean(axis=0)
    draws = np.random.default_rng(0).integers(0, 1500, size=(1000, 1500))
    lo, hi = np.quantile(per_context[draws].mean(axis=1), [.025, .975])
    got = paired_context_bootstrap(values, resamples=1000)
    assert got['ci95_low'] == lo and got['ci95_high'] == hi


def test_depth_offset_uses_reference_optimum_even_when_absent():
    ref = {i: dict(feasible=True, mass=m, depth_mm=h)
           for i, m, h in [(1, 100, 550), (0, 100, 500), (2, 105, 555)]}
    r = diversity_from_records([1, 2] * 25, ref)
    assert r['reference_depth_separated'] == 3
    assert r['reference_depth_offset_from_optimum'] == 2
    assert r['depth_separated'] == 0 and r['depth_offset_from_optimum'] == 2
    empty = diversity_from_records([0] * 50, {0: dict(feasible=False)})
    assert empty['depth_offset_from_optimum'] is None
    assert empty['reference_depth_offset_from_optimum'] == 0


def test_holm_keeps_four_slots_and_checks_direction():
    from ub_rl.p12b_confirmatory import _adjust_family

    def row(name, p, d=1, lo=.5, hi=2):
        return dict(hypothesis=name, p_raw=p, mean_difference=d, ci95_low=lo,
                    ci95_high=hi, practical_threshold_met=True)

    for raw, d, lo, hi, expected in [
        (.0125, 1, .5, 2, None),
        (.01, 1, 0, 2, None),
        (.01, 1, -2, -.5, None),
        (.01, -1, .5, 2, None),
        (.01, 1, .5, 2, 'left_better'),
        (.01, -1, -2, -.5, 'right_better'),
    ]:
        rows = [row('P1', raw, d, lo, hi), row('P2', None), row('P3', None), row('P4', None)]
        result = _adjust_family(rows)
        assert result[0]['p_holm'] == pytest.approx(4 * raw)
        assert result[0]['candidate_direction'] == expected
        assert all(r['p_holm'] is None and r['candidate_direction'] is None for r in result[1:])
    with pytest.raises(ValueError):
        _adjust_family(rows[:3])


def test_integer_practical_margins():
    import numpy as np
    from ub_rl.p12b_confirmatory import _count_margin

    # Six one-call savings over ten seeds against three calls is exactly 20%.
    b = np.array([[3]])
    for changed in (2, 4):
        for n in (5, 6, 7):
            a = np.array([[changed]] * n + [[3]] * (10 - n))
            assert _count_margin('calls', a, b) == (n >= 6)
    assert _count_margin('diversity', np.ones((10, 1)), np.zeros((10, 1)))
    assert not _count_margin('diversity', np.eye(10), np.zeros((10, 10)))


def test_historical_no_opportunities_and_missing_ga(monkeypatch):
    from ub_rl import p12b_confirmatory as mod

    c = family()
    c['P2']['matched_calls_verified'] = False
    c['P3']['right_rows'][0]['value'] = None
    c['P4'].update(left_rows=[], right_rows=[])
    ids = {p: IDS if p != 'P4' else [] for p in c}
    monkeypatch.setattr(mod, 'exact_seed_permutation', lambda *args: pytest.fail('unexpected test'))
    r = confirmatory_family(c, selected_entry='f1_r1', expected_ids=ids, historical=True)
    assert r[0]['p_holm'] == 4 * 2 / 1024
    assert r[0]['arrangements'] == 1024 and r[0]['bootstrap_seed'] == 0
    assert [x['status'] for x in r[1:]] == [
        'unavailable_unmatched_cost', 'undefined_metric_requires_review', 'no_opportunity']
    assert all(x['p_raw'] is None and x['p_holm'] is None for x in r[1:])
    assert all('seed_test' not in x for x in r[1:])
