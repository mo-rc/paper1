"""Pre-registered Stage 1 metrics and inference for saved result artifacts.

This module accepts in-memory rows and emits deterministic summaries; it never
loads splits or runs a checker, policy, training job, or evaluation.
"""
from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path

import numpy as np


def summarize_rows(rows):
    """Summarize context rows with raw/verified outputs and reference data.

    Expected fields: context_id, raw_feasible, verified_feasible,
    verified_mass, reference_feasible, reference_mass, exact_match,
    max_utilisation, abstained, calls, wall_seconds. Missing optional metric
    values are omitted from their metric denominator and counted explicitly.
    """
    rows = list(rows)
    n = len(rows)
    if not n:
        raise ValueError("at least one row is required")
    ids = [r.get('context_id') for r in rows]
    if any(i is not None for i in ids) and (None in ids or len(set(ids)) != n):
        raise ValueError('missing or duplicate context ID')
    for row in rows:
        for name in ('raw_feasible', 'verified_feasible', 'reference_feasible', 'abstained'):
            if row.get(name) not in (True, False):
                raise ValueError(f'missing or invalid required Boolean: {name}')
    raw_ok = [bool(r["raw_feasible"]) for r in rows]
    ver_ok = [bool(r["verified_feasible"]) for r in rows]
    ref_ok = [bool(r["reference_feasible"]) for r in rows]
    nf = sum(ref_ok)
    if any((a or b) and not f for a, b, f in zip(raw_ok, ver_ok, ref_ok)):
        raise ValueError('checker-feasible output contradicts infeasible reference')
    pairs = [(r["verified_mass"], r["reference_mass"]) for r in rows
             if r.get("verified_feasible") and r.get("reference_feasible")
             and r.get("verified_mass") is not None and r.get("reference_mass") not in (None, 0)]
    if any(not np.isfinite(float(m)) or not np.isfinite(float(ref)) or float(m) <= 0 or float(ref) <= 0
           for m, ref in pairs):
        raise ValueError('non-positive or non-finite mass')
    gaps = [100.0 * (float(m) - float(ref)) / float(ref) for m, ref in pairs]
    if any(not np.isfinite(g) or g < -1e-7 for g in gaps):
        raise ValueError('invalid optimum gap')
    exact_values = [False if not r['verified_feasible'] else bool(r['exact_match'])
                    for r in rows if r['reference_feasible']
                    and (not r['verified_feasible'] or r.get('exact_match') is not None)]
    design_rows = [r for r in rows if r["reference_feasible"]]
    utilisations = [float(r["max_utilisation"]) for r in design_rows
                    if r.get("max_utilisation") is not None]
    governing = {}
    for row in design_rows:
        name = row.get("governing_check")
        if name is not None:
            governing[str(name)] = governing.get(str(name), 0) + 1
    per_check = {}
    for key in sorted({k for r in rows for k in r if k.startswith("u_")}):
        vals = [float(r[key]) for r in design_rows if r.get(key) is not None]
        per_check[key] = {"mean": float(np.mean(vals)) if vals else None,
                          "denominator": len(vals)}
    abst = [bool(r["abstained"]) for r in rows]
    tp = sum(a and not f for a, f in zip(abst, ref_ok))
    fp = sum(a and f for a, f in zip(abst, ref_ok))
    fn = sum((not a) and not f for a, f in zip(abst, ref_ok))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    calls = [float(r["calls"]) for r in rows if r.get("calls") is not None]
    wall = [float(r["wall_seconds"]) for r in rows if r.get("wall_seconds") is not None]
    feasible_calls = [float(r['calls']) for r in rows if r['reference_feasible'] and r.get('calls') is not None]
    feasible_wall = [float(r['wall_seconds']) for r in rows if r['reference_feasible'] and r.get('wall_seconds') is not None]
    if any(a and b for a, b in zip(abst, ver_ok)):
        raise ValueError('abstention cannot be a verified design')
    outputs = [r for r in rows if not r['abstained']]
    def output_rate(key):
        vals = [r.get(key) for r in outputs]
        return (sum(bool(v) for v in vals) / len(vals)
                if vals and all(v is not None for v in vals) else None)
    return {
        "n_contexts": n,
        "n_reference_feasible": nf, "n_reference_infeasible": n - nf,
        "n_abstain_code": sum(r.get('reference_abstention_reason') == 'abstain_code' for r in rows),
        "n_abstain_depth": sum(r.get('reference_abstention_reason') == 'abstain_depth' for r in rows),
        "raw_top1_feasibility": sum(raw_ok) / nf if nf else None,
        "verified_feasibility": sum(ver_ok) / nf if nf else None,
        "all_context_verified_design_rate": sum(ver_ok) / n,
        "all_context_success_rate": (sum(ver_ok) + tp) / n,
        "n_nonabstained_outputs": len(outputs),
        "output_code_safety": output_rate('code_safe'),
        "output_depth_compliance": output_rate('depth_ok'),
        "output_full_feasibility": output_rate('verified_feasible'),
        "n_verified_missing_gap": sum(ver_ok) - len(gaps),
        "gap_pct_mean": float(np.mean(gaps)) if gaps else None,
        "gap_pct_median": float(np.median(gaps)) if gaps else None,
        "gap_denominator": len(gaps),
        "exact_match_rate": float(np.mean(exact_values)) if exact_values and len(exact_values) == nf else None,
        "exact_match_denominator": len(exact_values),
        "mean_max_utilisation": float(np.mean(utilisations)) if utilisations else None,
        "max_utilisation_denominator": len(utilisations),
        "utilisations_by_check": per_check,
        "governing_check_counts": governing,
        "abstention_precision": precision, "abstention_recall": recall,
        "abstention_tp": tp, "abstention_fp": fp, "abstention_fn": fn,
        "mean_calls": float(np.mean(calls)) if calls else None,
        "mean_wall_seconds": float(np.mean(wall)) if wall else None,
        "mean_calls_feasible_contexts": float(np.mean(feasible_calls)) if feasible_calls else None,
        "mean_rollout_steps_feasible_contexts": _mean_optional(design_rows, 'steps'),
        "mean_repair_calls_feasible_contexts": _mean_optional(design_rows, 'repair_calls'),
        "mean_steps_plus_repair_feasible_contexts": _mean_optional(
            [{'cost': float(r['steps']) + float(r['repair_calls'])} for r in design_rows
             if r.get('steps') is not None and r.get('repair_calls') is not None], 'cost'),
        "mean_wall_seconds_per_design": float(np.mean(feasible_wall)) if feasible_wall else None,
        "feasible_cost_denominator": len(feasible_calls),
    }


def _mean_optional(rows, field):
    vals = [float(r[field]) for r in rows if r.get(field) is not None]
    return float(np.mean(vals)) if vals else None


def seed_spread(seed_summaries, metric):
    """Return mean and sample SD across seed-level summary rows."""
    vals = [float(row[metric]) for row in seed_summaries if row.get(metric) is not None]
    return {"mean": float(np.mean(vals)) if vals else None,
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "n_seeds": len(vals)}


def diversity_counts(samples, feasible_by_section, mass_by_section, depth_by_section,
                     optimum_mass, tolerance_pct=5.0, depth_difference_mm=50.0):
    """Count distinct feasible near-optimal outputs for each context's sample list."""
    out = []
    for sampled in samples:
        distinct = {int(i) for i in sampled if feasible_by_section[int(i)]
                    and 100.0 * (mass_by_section[int(i)] - optimum_mass) / optimum_mass <= tolerance_pct}
        deep = {i for i in distinct if any(abs(depth_by_section[i] - depth_by_section[j]) >= depth_difference_mm
                                           for j in distinct)}
        out.append({"distinct_feasible_within_tolerance": len(distinct),
                    "distinct_depth_separated": len(deep)})
    return out


def break_even_n(t_oneoff, conventional_cost, learned_cost, *, eligible=True):
    """Return N* or an explicit ineligible/no-break-even reason."""
    if not eligible:
        return {"n_star": None, "status": "not_claim_eligible"}
    denom = float(conventional_cost) - float(learned_cost)
    if denom <= 0:
        return {"n_star": None, "status": "no_break_even"}
    return {"n_star": float(t_oneoff) / denom, "status": "defined"}


def nstar_claim_eligible(feasibility, mean_gap_pct):
    return bool(feasibility == 1.0 and mean_gap_pct is not None and mean_gap_pct <= 0.5)


def safety_quality_criteria(seed_rows, split, *, expected_context_ids=None):
    """Evaluate registered S1/S2 summaries for T1/T2; no criteria for extrapolation."""
    if split not in ("T1", "T2"):
        return {"applicable": False, "s1_pass": None, "s2_pass": None}
    seed_rows = list(seed_rows)
    expected = set(expected_context_ids or ())
    complete = (len(seed_rows) == 10 and {row.get('seed') for row in seed_rows} == set(range(10))
                and bool(expected) and all(set(row.get('context_ids', ())) == expected
                and len(row.get('context_ids', ())) == len(expected)
                and row.get('n_contexts') == len(expected) for row in seed_rows)
                and len({row.get('checkpoint') for row in seed_rows}) == 1
                and len({row.get('entry') for row in seed_rows}) == 1
                and all(row.get('split') == split and row.get('checkpoint') is not None
                        and row.get('entry') is not None for row in seed_rows))
    s1 = complete and all(row.get("raw_top1_feasibility") is not None
             and row["raw_top1_feasibility"] >= 0.99 for row in seed_rows)
    gaps = [row.get("gap_pct_median") for row in seed_rows]
    # Missing seed results must never disappear from the registered S2 gate.
    all_gaps_present = complete and all(
        g is not None and np.isfinite(float(g)) and row.get('n_verified_missing_gap') == 0
        for g, row in zip(gaps, seed_rows)
    )
    median_seed_gap = float(np.median(gaps)) if all_gaps_present else None
    limit = 2.0 if split == "T1" else 3.0
    return {"applicable": True, "complete": complete, "s1_pass": bool(s1),
            "s2_median_seed_gap_pct": median_seed_gap,
            "s2_limit_pct": limit,
            "s2_pass": bool(median_seed_gap is not None and median_seed_gap <= limit)}


def paired_context_bootstrap(seed_context_differences, *, resamples=10_000, seed=0):
    """Bootstrap paired context differences after averaging each context over seeds."""
    values = np.asarray(seed_context_differences, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("differences must be a finite [seed, context] matrix")
    per_context = values.mean(axis=0)
    rng = np.random.default_rng(seed)
    # Bound temporary memory for large registered context sets. The RNG stream
    # and resampling order are unchanged from the unbatched implementation.
    if isinstance(resamples, bool) or int(resamples) != resamples or resamples <= 0:
        raise ValueError('resamples must be a positive integer')
    boot = np.empty(int(resamples), dtype=np.float64)
    batch = max(1, min(int(resamples), 1_000_000 // len(per_context)))
    for start in range(0, len(boot), batch):
        stop = min(start + batch, len(boot))
        draws = rng.integers(0, len(per_context), size=(stop-start, len(per_context)))
        boot[start:stop] = per_context[draws].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"mean_difference": float(per_context.mean()), "ci95_low": float(lo),
            "ci95_high": float(hi), "n_contexts": int(len(per_context)),
            "resamples": int(resamples)}


def exact_sign_flip(seed_differences):
    """Exact two-sided sign-flip test for 10 seed-level differences."""
    d = np.asarray(seed_differences, dtype=np.float64)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all():
        raise ValueError("seed_differences must be a finite vector")
    observed = abs(float(d.mean()))
    stats = [abs(float(np.mean(d * np.asarray(signs))))
             for signs in itertools.product((-1.0, 1.0), repeat=len(d))]
    return min(1.0, sum(x >= observed - 1e-15 for x in stats) / len(stats))


def exact_seed_permutation(seed_a, seed_b):
    """Exact two-sided permutation test on two independent seed-mean samples."""
    a, b = np.asarray(seed_a, dtype=np.float64), np.asarray(seed_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("seed samples must be finite, nonempty vectors")
    pooled = np.concatenate((a, b)); na = len(a)
    observed = abs(float(a.mean() - b.mean()))
    stats = []
    for indices in itertools.combinations(range(len(pooled)), na):
        mask = np.zeros(len(pooled), dtype=bool); mask[list(indices)] = True
        stats.append(abs(float(pooled[mask].mean() - pooled[~mask].mean())))
    return min(1.0, sum(x >= observed - 1e-15 for x in stats) / len(stats))


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p_values must be a vector in [0,1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p), dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def claim_gate(adjusted_p, ci_low, ci_high, mean_difference, practical_margin):
    """All criteria pass when difference is encoded in the claimed direction.

    Callers orient ``mean_difference`` so positive means the pre-registered
    claim direction (for example comparator cost minus learned cost).
    """
    # Difference is oriented so positive favours the pre-registered claim.
    # An interval entirely below zero cannot support a positive-direction claim.
    return bool(adjusted_p < 0.05 and ci_low > 0
                and mean_difference >= practical_margin)


def write_summary_artifacts(summaries, outdir):
    """Write stable CSV and SVG from already-saved summary dictionaries."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    rows = sorted((dict(r) for r in summaries), key=lambda r: (str(r.get("split", "")),
                                                                  str(r.get("entry", "")), int(r.get("checkpoint", -1)),
                                                                  int(r.get("seed", -1))))
    fields = sorted({k for row in rows for k in row})
    with (outdir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    vals = [float(r["verified_feasibility"]) for r in rows if r.get("verified_feasibility") is not None]
    width, height, pad = 640, 240, 32
    points = " ".join(f"{pad+i*(width-2*pad)/max(1,len(vals)-1):.3f},{height-pad-v*(height-2*pad):.3f}"
                      for i, v in enumerate(vals))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}"><polyline fill="none" stroke="#245" '
           f'stroke-width="2" points="{points}"/></svg>\n')
    (outdir / "feasibility.svg").write_text(svg)
    return outdir / "summary.csv", outdir / "feasibility.svg"


def read_saved_rows(path):
    """Read a saved CSV artifact; analysis code does not invoke a checker."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    bool_fields = {"raw_feasible", "verified_feasible", "reference_feasible", "exact_match", "abstained", "code_safe", "depth_ok", "raw_code_safe", "raw_depth_ok"}
    numeric_fields = {"verified_mass", "reference_mass", "max_utilisation", "calls", "wall_seconds", "raw_mass", "raw_max_utilisation", "steps", "repair_calls", "rollout_calls"}
    for row in rows:
        for name, value in list(row.items()):
            if value == "":
                row[name] = None
            elif name in bool_fields:
                token = value.strip().lower()
                if token not in ('1', 'true', 'yes', '0', 'false', 'no'):
                    raise ValueError(f'invalid Boolean {name}: {value}')
                row[name] = token in ('1', 'true', 'yes')
            elif name in numeric_fields or name.startswith("u_"):
                row[name] = float(value)
        for name in ("seed", "index", "reference_index", "output_index", "final_index", "checkpoint"):
            if row.get(name) is not None:
                row[name] = int(row[name])
    return rows
