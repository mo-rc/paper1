"""Separate P13 entry point. No key, annotated freeze or signed order exists at preparation."""

import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from . import harness, agents  # import agents to register the four factories
from .baselines import CountingChecker
from .catalogue import parse_workbook
from .checker import Checker
from .p12b_eval import WORKBOOK, join_saved_evaluation
from .p12b_protocol import ORDER, rank
from .p12b_validation import CHECKPOINTS, _typed
from .p12b_analysis import summarize_rows
from .splits import sha256_file as sha

ROOT = harness.ROOT
REFERENCE = ROOT / 'results/baselines1/enumeration_val.csv'
MATRIX = [(e, s) for e in ORDER for s in range(10)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(x):
    return json.dumps(x, sort_keys=True, allow_nan=False).encode()


def save(path, x):
    with path.open('xb') as f:
        f.write(encode(x))


def configurations():
    ledger = ROOT / 'paper/tables/p12b_frozen_configs.csv'
    with ledger.open(newline='') as f:
        records = list(csv.DictReader(f))
    require(len(records) == 40, 'wrong matrix size')
    configs = {}
    for row in records:
        key = entry, seed = row['entry'], int(row['seed'])
        name = f'configs/p12b/{entry}_seed{seed}.json'
        require(key in MATRIX and key not in configs and name == row['config_path'], 'wrong config')
        raw = json.loads((ROOT / name).read_bytes())
        canonical = json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()
        require(hashlib.sha256(canonical).hexdigest() == row['config_sha256'], 'config digest')
        cfg = harness.RunConfig.from_dict(raw)
        require(
            (cfg.entry, cfg.seed) == key
            and cfg.budget == 200000
            and cfg.checkpoints == CHECKPOINTS
            and cfg.eval_contexts == 'val'
            and cfg.eval_repair is True
            and cfg.budget_includes_eval is False
            and raw['provisional'] is True,
            'config protocol',
        )
        configs[key] = replace(cfg, provisional=False)
    return configs


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def source():
    head = git('rev-parse', 'HEAD')
    require(not git('status', '--porcelain', '--untracked-files=all'), 'dirty source')
    tag = 'refs/tags/p12b-freeze'
    require(
        git('cat-file', '-t', tag) == 'tag' and git('rev-parse', tag + '^{}') == head,
        'missing or incorrect annotated freeze',
    )
    git('merge-base', '--is-ancestor', '8c1690220dfd3719bcfad8179f7959917c978d12', head)
    git('ls-files', '--error-unmatch', 'docs/p13-reviewer.pem')
    return head


def authorize(order, phase, dest, evidence=None):
    """Signature over canonical order bytes. Key must be reviewed and tracked at freeze."""
    head = source()
    blob = order.read_bytes()
    subprocess.run(
        [
            'openssl',
            'dgst',
            '-sha256',
            '-verify',
            str(ROOT / 'docs/p13-reviewer.pem'),
            '-signature',
            str(order) + '.sig',
        ],
        input=blob,
        check=True,
        capture_output=True,
    )
    for check in ('freeze', 'baselines'):
        subprocess.run(
            [sys.executable, str(ROOT / f'scripts/audit_p12b_{check}.py')],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    configs = configurations()
    expected = order_record(phase, dest, evidence, head, configs)
    require(blob == encode(expected), 'order mismatch')
    return configs, head, hashlib.sha256(blob).hexdigest()


def order_record(phase, dest, evidence, head, configs):
    return dict(
        phase=phase,
        destination=str(dest.resolve()),
        commit=head,
        freeze=git('rev-parse', 'refs/tags/p12b-freeze'),
        matrix={
            f'{e}/{s}': hashlib.sha256(encode(asdict(c))).hexdigest() for (e, s), c in configs.items()
        },
        workbook=sha(ROOT / WORKBOOK),
        splits=sha(ROOT / 'data/splits/SHA256SUMS'),
        evidence=evidence,
        reference=sha(REFERENCE),
        reference_meta=sha(Path(str(REFERENCE) + '_meta.json')),
    )


def network(agent, entry):
    return getattr(agent, {'f0_r1': 'policy', 'f2_r3': 'net'}.get(entry, 'online'))


def verify_run(folder, cfg, head):
    meta = json.loads((folder / 'run_meta.json').read_bytes())
    for name in ('entry', 'seed', 'budget', 'eval_contexts', 'eval_repair', 'budget_includes_eval'):
        require(encode(meta[name]) == encode(getattr(cfg, name)), 'run identity')
    require(
        meta['status'] == 'complete'
        and meta['commit'] == head
        and meta['config_sha256'] == hashlib.sha256(encode(asdict(cfg))).hexdigest(),
        'run protocol',
    )
    for field, name in [
        ('environment', 'envs'),
        ('checker', 'checker'),
        ('agents', 'agents'),
        ('agent_rc', 'agent_rc'),
        ('replay', 'replay'),
        ('harness', 'harness'),
    ]:
        require(meta[field + '_sha256'] == sha(ROOT / f'src/ub_rl/{name}.py'), 'source mismatch')
    require(
        meta['train_split_sha256'] == sha(ROOT / 'data/splits/train.csv')
        and meta['catalogue_workbook_sha256'] == sha(ROOT / WORKBOOK),
        'data mismatch',
    )
    fields = ('training_calls', 'eval_calls', 'repair_calls', 'verification_calls')
    require(
        all(type(meta[k]) is int and meta[k] >= 0 for k in fields)
        and meta['training_calls'] == 200000
        and meta['unused_calls'] == 0
        and meta['total_calls'] == sum(meta[k] for k in fields),
        'call budget',
    )
    with (folder / 'run.jsonl').open() as f:
        events = [json.loads(line) for line in f if line.strip()]
    summary = [r for r in events if r['event'] == 'summary']
    require(
        len(summary) == 1
        and summary[0] == events[-1]
        and all(meta[k] == v for k, v in summary[0].items() if k != 'event')
        and set(fields) <= summary[0].keys(),
        'run summary',
    )
    expected = [dict(threshold=c, training_calls=c) for c in CHECKPOINTS]
    require(
        meta['checkpoints'] == expected
        and [r for r in events if r['event'] == 'checkpoint']
        == [dict(r, event='checkpoint') for r in expected],
        'checkpoint history',
    )
    evaluations = [r for r in events if r['event'] == 'eval']
    require(
        [r['threshold'] for r in evaluations] == list(CHECKPOINTS)
        and all(sum(r[k] for r in evaluations) == meta[k] for k in fields[1:]),
        'evaluation totals',
    )
    for event in evaluations:
        with (folder / f"eval_{event['threshold']}.csv").open() as f:
            rows = list(csv.DictReader(f))
        require(
            len(rows) == event['n_contexts']
            and event['verification_calls'] == 0
            and all(
                sum(int(row[k]) for row in rows) == event[field]
                for k, field in [
                    ('calls', 'eval_calls'),
                    ('repair_calls', 'repair_calls'),
                    ('steps', 'eval_steps'),
                ]
            ),
            'evaluation counter mismatch',
        )
    names = ['run.jsonl', 'run_meta.json']
    for c in CHECKPOINTS:
        names.extend([f'checkpoint_{c}.pt', f'eval_{c}.csv', f'eval_details_{c}.csv', f'policy_{c}.pt'])
    require(
        all((folder / n).is_file() and not (folder / n).is_symlink() for n in names), 'artifact type'
    )
    return {n: sha(folder / n) for n in names}


def training(dest, configs, head, order_hash):
    manifest = dict(
        commit=head,
        order=order_hash,
        runs={},
        python=sys.version,
        torch=str(torch.__version__),
        numpy=np.__version__,
        platform=platform.platform(),
        cpu=platform.processor(),
    )
    torch.use_deterministic_algorithms(True)
    for entry, seed in MATRIX:
        cfg = configs[entry, seed]
        folder = dest / entry / f'seed{seed}'
        folder.mkdir(parents=True)
        harness._seed_all(seed)
        kc = CountingChecker(Checker(parse_workbook(ROOT / WORKBOOK)[0].mass_ordered(False)))
        agent = harness.AGENTS[entry](cfg, harness.make_env(entry, kc))
        start = time.perf_counter()
        harness.run(cfg, agent, kc, folder)
        elapsed = time.perf_counter() - start
        require(source() == head, 'source changed')
        manifest['runs'][f'{entry}/{seed}'] = dict(seconds=elapsed, files=verify_run(folder, cfg, head))
    save(dest / 'runs.json', manifest)


def validation(runs, configs, head):
    manifest = json.loads((runs / 'runs.json').read_bytes())
    require(
        manifest['commit'] == head and set(manifest['runs']) == {f'{e}/{s}' for e, s in MATRIX},
        'manifest identity',
    )
    with (ROOT / 'data/splits/val.csv').open() as f:
        ids = [r['id'] for r in csv.DictReader(f)]
    summaries = []
    for e, s in MATRIX:
        folder = runs / e / f'seed{s}'
        record = manifest['runs'][f'{e}/{s}']
        require(verify_run(folder, configs[e, s], head) == record['files'], 'changed run')
        for c in CHECKPOINTS:
            rows = list(_typed(join_saved_evaluation(folder, c, REFERENCE, ROOT)))
            require([r['context_id'] for r in rows] == ids, 'V coverage')
            summaries.append(dict(entry=e, seed=s, checkpoint=c, split='V', **summarize_rows(rows)))
    final = [dict(r, context_ids=ids) for r in summaries if r['checkpoint'] == 200000]
    return dict(selection=rank(final, ids), summaries=summaries, runs=sha(runs / 'runs.json'))


def load_policy(cfg, kc, folder, files, cp=200000):
    path = folder / f'policy_{cp}.pt'
    require(cp in CHECKPOINTS and sha(path) == files[path.name], 'inference weights digest')
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(
        (state['entry'], state['seed'], state['threshold'], state['training_calls'])
        == (cfg.entry, cfg.seed, cp, cp)
        and encode(state['config']) == encode(asdict(cfg)),
        'weights identity',
    )
    harness._seed_all(cfg.seed)
    agent = harness.AGENTS[cfg.entry](cfg, harness.make_env(cfg.entry, kc))
    model = network(agent, cfg.entry)
    require(all(torch.isfinite(t).all() for t in state['weights'].values()), 'nonfinite weights')
    model.load_state_dict(state['weights'], strict=True)
    model.eval()
    return agent


@torch.inference_mode()
def evaluate(cfg, agent, kc, ids, contexts, folder):
    """Reuse the actual counted harness. Bind its positional toy labels to independently loaded IDs."""
    from .p12b_eval import write_rows, _csv

    require(len(ids) == len(contexts) == len(set(ids)) and len(ids) > 0, 'context coverage')
    folder.mkdir(parents=True)
    start = kc.sections
    counts = harness._evaluate(
        replace(cfg, eval_contexts=list(contexts)),
        agent,
        harness.make_env(cfg.entry, kc),
        kc,
        folder,
        200000,
        lambda _: None,
    )
    rows = _csv(folder / 'eval_details_200000.csv')
    require(
        len(rows) == len(ids)
        and sum(int(r['calls']) for r in rows) == kc.sections - start == sum(counts.values()),
        'counted evaluation mismatch',
    )
    for j, row in enumerate(rows):
        require(row['context_id'] == f'toy-{j}' and int(row['index']) == j, 'evaluation ordering')
        row['context_id'] = ids[j]
        ix = int(row['final_index'])
        require(0 <= int(row['output_index']) < len(kc) and -1 <= ix < len(kc), 'invalid geometry')
        require(
            (ix == -1 and row['abstained'] == '1' and row['verified_feasible'] == '0')
            or (
                ix >= 0
                and row['abstained'] == '0'
                and row['verified_feasible'] == row['code_safe'] == row['depth_ok'] == '1'
            ),
            'unsafe return',
        )
    write_rows(folder / 'designs.csv', rows)
    return counts


@torch.inference_mode()
def sample(cfg, agent, kc, ctx, split, identifier, temp=None):
    """Raw policy draws with fresh episode caches. Common F1 streams across V temperatures."""
    from .p12b_protocol import TEMPERATURES

    f1 = cfg.entry == 'f1_r1'
    require((f1 and temp in TEMPERATURES) or (cfg.entry == 'f2_r3' and temp is None), 'P4 pairing')
    seed = int.from_bytes(
        hashlib.sha256(encode([split, identifier, cfg.entry, cfg.seed])).digest()[:8], 'big'
    )
    rng = np.random.default_rng(seed)
    env = harness.make_env(cfg.entry, kc)
    start = kc.sections
    draws = []
    calls = []
    for _ in range(50):
        before = kc.sections
        env.reset(ctx)
        if f1:
            for _ in range(harness.N_MAX + 1):
                probs = torch.softmax(agent._q(env.obs()).double() / temp, dim=-1).numpy()
                env.step(rng.choice(agents.F1_ACTIONS, p=probs))
                if env.done:
                    break
            require(env.done, 'unterminated F1')
            idx = env.i
        else:
            p = agent.joint_probs(env.obs()).astype(float)
            idx = int(rng.choice(len(kc), p=p / p.sum()))
            kc.evaluate_context(ctx, [idx])
        draws.append(int(idx))
        calls.append(kc.sections - before)
    return dict(
        entry=cfg.entry,
        seed=cfg.seed,
        context_id=identifier,
        split=split,
        checkpoint=200000,
        temperature=temp,
        draws=50,
        indices=draws,
        stream=seed,
        calls=kc.sections - start,
        draw_calls=calls,
    )


def opportunities(kc, ids, contexts):
    require(len(ids) == len(set(ids)) == len(contexts), 'reference coverage')
    refs = {}
    for i, ctx in zip(ids, contexts):
        valid = kc.evaluate_context(ctx)['feasible']
        masses = kc.mass[valid]
        if len(masses) and sum(masses <= 1.05 * min(masses)) >= 3:
            refs[i] = {
                j: dict(feasible=bool(ok), mass=float(kc.mass[j]), depth_mm=float(kc.h[j]))
                for j, ok in enumerate(valid)
            }
    return refs


def split_report(dest, runs, configs, split, temp=None):
    from .splits import load_split
    from .p12b_confirmatory import diversity_from_records
    from .p12b_protocol import temperature, TEMPERATURES

    val = split == 'val'
    require(
        (val and temp is None)
        or (split in {f'test_t{i}' for i in range(1, 6)} and temp in TEMPERATURES),
        'invalid split protocol',
    )
    source_rows, contexts = load_split(split, root=ROOT / 'data/splits')
    ids = [r['id'] for r in source_rows]
    kc = CountingChecker(Checker(parse_workbook(ROOT / WORKBOOK)[0].mass_ordered(False)))
    refs = opportunities(kc, ids, contexts)
    report = dict(
        split=split,
        split_sha256=sha(ROOT / f'data/splits/{split}.csv'),
        reference_calls=kc.sections,
        opportunity_ids=list(refs),
        runs={},
    )
    manifest = json.loads((runs / 'runs.json').read_bytes())
    scores = []
    sample_calls = 0
    for e, s in MATRIX:
        if val and e != 'f1_r1':
            continue
        name = f'{e}/{s}'
        cfg = configs[e, s]
        files = manifest['runs'][name]['files']
        agent = load_policy(cfg, kc, runs / e / f'seed{s}', files)
        folder = dest / split / e / f'seed{s}'
        counts = {}
        if val:
            folder.mkdir(parents=True)
        else:
            counts = evaluate(cfg, agent, kc, ids, contexts, folder)
        if e in ('f1_r1', 'f2_r3'):
            with (folder / 'samples.jsonl').open('xb') as f:
                for i, ctx in zip(ids, contexts):
                    if i not in refs:
                        continue
                    for t in (TEMPERATURES if val else [temp if e == 'f1_r1' else None]):
                        r = sample(cfg, agent, kc, ctx, 'V' if val else split, i, t)
                        sample_calls += r['calls']
                        r.update(diversity_from_records(r['indices'], refs[i]))
                        f.write(encode(r) + b'\n')
                        if val:
                            scores.append(
                                {k: v for k, v in r.items() if k not in ('indices', 'draw_calls')}
                            )
        meta = dict(
            entry=e,
            seed=s,
            checkpoint=200000,
            counts=counts,
            split=split,
            weights=files['policy_200000.pt'],
            files={p.name: sha(p) for p in folder.iterdir()},
        )
        save(folder / 'meta.json', meta)
        report['runs'][name] = sha(folder / 'meta.json')
    report['sample_calls'] = sample_calls
    report['temperature'] = temperature(scores, refs) if val else temp
    return report


def verify_prior(folder, phase, head, evidence, output):
    receipt = json.loads((folder / 'complete.json').read_bytes())
    require(
        not (folder / 'failed.json').exists() and receipt[output] == sha(folder / output),
        'incomplete prior phase',
    )
    blob = (folder / 'approved.json').read_bytes()
    subprocess.run(
        [
            'openssl',
            'dgst',
            '-sha256',
            '-verify',
            str(ROOT / 'docs/p13-reviewer.pem'),
            '-signature',
            str(folder / 'approved.sig'),
        ],
        input=blob,
        check=True,
        capture_output=True,
    )
    order = json.loads(blob)
    require(
        order['phase'] == phase
        and order['commit'] == head
        and order['evidence'] == evidence
        and order['destination'] == str(folder.resolve()),
        'prior authorization',
    )
    require(
        blob == encode(order_record(phase, folder, evidence, head, configurations())),
        'prior order mismatch',
    )
    if phase == 'train':
        require(
            json.loads((folder / output).read_bytes())['order'] == hashlib.sha256(blob).hexdigest(),
            'training authorization mismatch',
        )


def execute(phase, order, dest, runs=None, selection=None):
    require(phase in ('train', 'validate', 'heldout'), 'unknown phase')
    require(
        (runs is None) == (phase == 'train') and (selection is None) == (phase != 'heldout'),
        'phase inputs',
    )
    evidence = None if runs is None else {'runs': sha(runs / 'runs.json')}
    if selection is not None:
        evidence['selection'] = sha(selection)
    configs, head, auth = authorize(order, phase, dest, evidence)
    require(not dest.resolve().is_relative_to(ROOT.resolve()), 'outputs must be external')
    dest.mkdir(parents=True)
    try:
        torch.use_deterministic_algorithms(True)
        (dest / 'approved.json').write_bytes(order.read_bytes())
        (dest / 'approved.sig').write_bytes(Path(str(order) + '.sig').read_bytes())
        require(sha(dest / 'approved.json') == auth, 'changed authorization')
        save(dest / 'order.json', dict(phase=phase, sha256=auth, commit=head, evidence=evidence))
        if phase == 'train':
            training(dest, configs, head, auth)
        else:
            verify_prior(runs, 'train', head, None, 'runs.json')
            require(sha(runs / 'runs.json') == evidence['runs'], 'changed evidence')
            report = validation(runs, configs, head)
            require(sha(runs / 'runs.json') == evidence['runs'], 'manifest changed during validation')
            if phase == 'validate':
                report['sampling'] = split_report(dest, runs, configs, 'val')
                save(dest / 'selection.json', report)
            else:
                require(
                    selection.name == 'selection.json' and sha(selection) == evidence['selection'],
                    'selection digest',
                )
                verify_prior(
                    selection.parent, 'validate', head, {'runs': evidence['runs']}, 'selection.json'
                )
                frozen = json.loads(selection.read_bytes())
                sampling = frozen.pop('sampling')
                require(
                    encode(frozen) == encode(report) and sampling['split'] == 'val', 'V lock mismatch'
                )
                for i in range(1, 6):
                    split = f'test_t{i}'
                    save(
                        dest / f'{split}.json',
                        split_report(dest, runs, configs, split, sampling['temperature']),
                    )
                from .p12b_results import analyze

                save(
                    dest / 'analysis.json',
                    analyze(ROOT, runs, dest, report['selection']['selected_entry']),
                )
        require(source() == head, 'changed source')
        save(dest / 'complete.json', {p.name: sha(p) for p in dest.iterdir() if p.is_file()})
    except BaseException as exc:
        save(dest / 'failed.json', dict(error=type(exc).__name__))
        raise


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['train', 'validate', 'heldout'])
    for name in ['order', 'dest', '--runs', '--selection']:
        parser.add_argument(name, type=Path)
    execute(**vars(parser.parse_args()))
