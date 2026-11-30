#!/usr/bin/env python3
"""Fixed fresh-R48 baseline comparison; no new generation/training/model selection."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

import numpy as np
from matched_core import (COUNT_KEYS, CountedRuntime, IntegrityError, Meter, array_hash,
                          best_grid_seed, ids_of, ladder, offsets10, random_uniform_seeds,
                          safe_abs, sha_file, subset, write_csv, write_json)
from stage3_inputs import environment, load_archive, load_json, prepare, require

HERE = Path(__file__).parent
DEFAULT_STAGE2 = Path('/root/project/dataset/rvnws_revision/results/global_center_finalization/fresh_stage2')


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode', choices=['inspect', 'smoke', 'full', 'summary', 'pack'], default='inspect')
    p.add_argument('--project', type=Path, default=Path('/root/project/dataset/math_agent_0731'))
    p.add_argument('--stage2-root', type=Path, default=DEFAULT_STAGE2)
    p.add_argument('--draw', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--frozen-policy', type=Path, help='Only relocate the exact policy named and hashed by Stage 2.')
    p.add_argument('--evaluator', type=Path)
    p.add_argument('--benchmark', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--expected-n', type=int, default=10000)
    p.add_argument('--smoke-samples', type=int, default=64)
    p.add_argument('--chunk-size', type=int, default=250)
    p.add_argument('--include-all-predictions', action='store_true', help='Pack all per-equation arrays, not only main methods and random B=10.')
    a = p.parse_args()
    for k in ('project', 'stage2_root', 'out'):
        setattr(a, k, getattr(a, k).expanduser().resolve())
    if min(a.expected_n, a.smoke_samples, a.chunk_size) < 1:
        p.error('Counts must be positive')
    if a.out == a.stage2_root or a.stage2_root in a.out.parents:
        p.error('Stage-3 output must be outside Stage-2 inputs/results. No writes to Stage 2.')
    return a


def make_plans(config, budget, repeats):
    budgets = list(config['budget_prefixes'])
    require(budget in budgets, 'Frozen budget not covered by fixed comparison plan.')
    plans = [dict(name='global_center', kind='global_center', budgets=budgets),
             dict(name='midpoint', kind='midpoint', budgets=budgets)]
    for b in budgets:
        plans.append(dict(name=f'uniform_starts_s{b}', kind='uniform_starts', budgets=[b], uniform_seed_count=b))
    for g in config['grid_sizes']:
        plans.append(dict(name=f'grid_best_g{g}', kind='grid_best', budgets=[1], grid_points=g))
    g = config['ranked_grid_points']
    plans.append(dict(name=f'grid_ranked_g{g}', kind='grid_ranked', budgets=budgets, grid_points=g))
    for r in range(repeats):
        plans.append(dict(name=f'random_r{r:03d}', kind='random', budgets=budgets, run_index=r))
    return plans


def seed_schedule(plan, inp, i, meter, runtime, root_seed):
    lo, hi = meter.lo, meter.hi
    mid = 0.5 * (lo + hi)
    kind = plan['kind']; fallback = False
    if kind == 'global_center':
        seeds = offsets10(float(inp['center'][i]), mid)
    elif kind == 'midpoint':
        seeds = offsets10(mid, mid)  # B=10 deliberately repeats midpoint, as in the old matched control.
    elif kind == 'uniform_starts':
        b = plan['uniform_seed_count']
        seeds = np.asarray([mid]) if b == 1 else np.linspace(lo, hi, b, dtype=np.float64)
        seeds = seeds[np.argsort(np.abs(seeds-mid), kind='stable')]
    elif kind == 'random':
        # Draw-qualified ID avoids conflating positional IDs reused by independent corpora.
        key = f"draw={inp['manifest']['draw_id']};seed={inp['draw_seed']};id={meter.eq_id}"
        seeds = random_uniform_seeds(key, lo, hi, plan['run_index'], root_seed, 10)
    elif kind in ('grid_best', 'grid_ranked'):
        xs = np.linspace(lo, hi, plan['grid_points'], dtype=np.float64)
        meter.phase = 'search'
        with runtime.use(meter):
            try:
                ys = runtime.f(meter.spec, xs[None, :])[0]
            except Exception:
                ys = np.full(len(xs), np.inf)
        if kind == 'grid_best':
            seed, fallback = best_grid_seed(xs, ys, lo, hi)
            seeds = np.asarray([seed])
        else:
            scores = safe_abs(ys)
            fallback = not np.isfinite(scores).any()
            seeds = np.full(10, mid) if fallback else xs[np.argsort(scores, kind='stable')[:10]]
    else:
        raise IntegrityError(f'Unknown method kind: {kind}')
    return np.asarray(seeds, dtype=np.float64), int(fallback)


def protocol_record(args, inp, config, plans, env):
    source_hashes = {p.name: sha_file(p) for p in sorted(HERE.glob('*.py'))}
    rec = {'schema': 'fresh_r48_matched_stage3_v1', 'mode': args.mode,
           'draw_id': args.draw, 'generator_seed': inp['draw_seed'], 'input': inp['manifest'],
           'numerical_protocol': {'tol': inp['tol'], 'maxiter': inp['maxiter'], 'domain': inp['policy']['domain']},
           'frozen_primary_method': f"global_center_b{inp['budget']}",
           'plans': plans, 'comparison_config': config, 'chunk_size': args.chunk_size,
           'code_hashes': source_hashes, 'numerical_environment': env,
           'model_selection': 'disabled: all planned baselines reported; frozen method unchanged',
           'search_rule': 'Grid-best/ranked charge G function queries before Newton; uniform starts have no pre-scan.',
           'seed_order_rule': 'Fixed offsets and clipping; duplicate clipped seeds retained and reported.',
           'prefix_accounting': 'Reuse one max-budget trajectory, but report each prefix as its standalone search+correction+one-final-gate cost.',
           'timing_scope': 'No new global neural inference; replay duration is not algorithm latency.',
           'residual_reporting': 'Original-equation float64 gate; keep failures/nonfinite values in success denominator.',
           'scope': 'Matched comparison on fresh draw already evaluated in Stage 2; not a new unseen test or training-seed study.'}
    fp = hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()
    p = args.out / 'protocol.json'
    if p.is_file():
        require(args.resume, 'Output already has protocol; use --resume or a new output directory.')
        old = load_json(p)
        require(old.get('fingerprint') == fp, 'Resume refused: source, input, environment or fixed protocol changed.')
    write_json(p, {'fingerprint': fp, **rec})
    return fp


def save_npz_atomic(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def records_arrays(records, inp, indices, plan, budget):
    require(records and all(set(r) == set(records[0]) for r in records), 'Inconsistent record schema.')
    a = {k: np.asarray([r[k] for r in records]) for k in records[0]}
    n = len(records)
    a['equation_id'] = np.asarray(inp['spec']['equation_id'])[indices]
    a['family_id'] = inp['family'][indices]
    a['draw_id'] = np.full(n, inp['manifest']['draw_id'], dtype=np.int16)
    a['generator_seed'] = np.full(n, inp['draw_seed'], dtype=np.int64)
    a['nf_proposal_accounted'] = np.zeros(n, dtype=np.int64)
    a['nf_total_accounted'] = a['nf_search'] + a['nf_correction'] + a['nf_verification']
    a['seed_budget'] = np.full(n, budget, dtype=np.int16)
    a['run_index'] = np.full(n, plan.get('run_index', -1), dtype=np.int16)
    return a


def compute_chunk(plan, inp, runtime, solver, start, end, config):
    recs = {b: [] for b in plan['budgets']}
    for i in range(start, end):
        meter = Meter(subset(inp['spec'], np.asarray([i], dtype=np.int64)), inp['lo'][i], inp['hi'][i])
        seeds, fallback = seed_schedule(plan, inp, i, meter, runtime, config['random_root_seed'])
        snaps = ladder(runtime, solver, meter, seeds, plan['budgets'], inp['tol'], inp['maxiter'])
        for b, rec in snaps.items():
            used = int(rec['attempts']); clipped = np.clip(seeds, meter.lo, meter.hi)
            rec.update(initial_seed=float(clipped[0]),
                       duplicate_seed_slots_in_budget=b-len(np.unique(clipped[:b])),
                       duplicate_seed_slots_attempted=used-len(np.unique(clipped[:used])),
                       terminal_midpoint_attempted=int(used == 10 and plan['kind'] in ('global_center', 'midpoint')),
                       sampling_no_finite_valid_value_fallback=fallback)
            recs[b].append(rec)
    idx = np.arange(start, end, dtype=np.int64)
    payload = {}
    for b, records in recs.items():
        payload.update({f'b{b}__{k}': v for k, v in records_arrays(records, inp, idx, plan, b).items()})
    return payload


def reference_check(args, inp, a):
    ref = inp['reference']
    require(ids_of(a) == ids_of(ref), 'Reference check ID order mismatch.')
    keys = list(COUNT_KEYS) + ['x_final', 'solver_residual', 'residual', 'success',
            'iterations_solver_reported', 'attempts', 'corrector_direct_f_requests',
            'derivative_requests', 'nf_total_accounted', 'nf_proposal_accounted']
    details = {}; mismatches = []
    for k in keys:
        require(k in ref and k in a, f'Reference check missing {k}')
        x, y = np.asarray(a[k]), np.asarray(ref[k])
        require(x.shape == y.shape, f'Reference shape differs for {k}')
        equal = (x == y)
        if x.dtype.kind in 'fc':
            equal |= np.isnan(x) & np.isnan(y)
        details[k] = {'equal_count': int(np.sum(equal)), 'n': len(x)}
        if not np.all(equal):
            for j in np.flatnonzero(~equal)[:5]:
                mismatches.append({'key': k, 'equation_id': ids_of(a)[j],
                                   'current': x[j].item(), 'stage2': y[j].item()})
    report = {'status': 'pass' if not mismatches else 'mismatch', 'n': len(a['success']),
              'draw_id': args.draw, 'frozen_budget': inp['budget'], 'fields': details,
              'success_count': int(np.sum(a['success'])), 'nf_total_mean': float(np.mean(a['nf_total_accounted'])),
              'nd_mean': float(np.mean(a['nd_requested'])), 'mismatch_examples': mismatches,
              'comparison': 'exact numeric equality with equal NaNs; no automatically relaxed tolerances'}
    write_json(args.out / 'audit' / 'stage2_reference_check.json', report)
    require(not mismatches, 'Frozen-method result differs from Stage 2. Stopping before baselines; see audit/stage2_reference_check.json.')
    print(f'[REFERENCE PASS] same roots, residuals, success and costs on {len(a["success"])} equations.', flush=True)


def verify_receipt(out, receipt, fingerprint):
    require(receipt.get('protocol_fingerprint') == fingerprint, 'Cached result protocol differs.')
    for rel, expected in receipt['hashes'].items():
        p = out / rel
        require(p.is_file() and sha_file(p) == expected, f'Cached file missing/corrupt: {p}')


def run_group(args, inp, plan, runtime, solver, config, fp):
    from stage3_report import summarize_arrays
    marker = args.out / 'groups' / f"{plan['name']}.json"
    if marker.is_file():
        require(args.resume, 'Completed group exists without --resume.')
        receipt = load_json(marker); verify_receipt(args.out, receipt, fp)
        if plan['kind'] == 'global_center':
            reference_check(args, inp, load_archive(args.out / 'predictions' / f"global_center_b{inp['budget']}.npz"))
        print('[RESUME GROUP]', plan['name'], flush=True)
        return receipt
    n = len(inp['center']); parts = []; new_rows = 0
    started = time.perf_counter()
    print(f"\n[GROUP] {plan['name']} budgets={plan['budgets']} n={n}", flush=True)
    for start in range(0, n, args.chunk_size):
        end = min(start + args.chunk_size, n)
        path = args.out / 'chunks' / plan['name'] / f'{start:06d}_{end:06d}.npz'
        meta = path.with_suffix('.json')
        if meta.is_file():
            require(args.resume, 'Chunk exists without --resume.')
            verify_receipt(args.out, load_json(meta), fp)
            print(f'  [REUSE CHUNK] {end}/{n}', flush=True)
        else:
            arr = compute_chunk(plan, inp, runtime, solver, start, end, config)
            save_npz_atomic(path, arr)
            write_json(meta, {'protocol_fingerprint': fp, 'start': start, 'end': end,
                              'plan_name': plan['name'], 'hashes': {str(path.relative_to(args.out)): sha_file(path)}})
            new_rows += end-start
            seconds = time.perf_counter()-started
            eta = seconds/max(1, new_rows)*(n-end)
            nb = plan['budgets'][-1]
            chunk_success = int(np.sum(arr[f'b{nb}__success']))
            print(f'  {end}/{n} chunk_success(B={nb})={chunk_success}/{end-start} '
                  f'elapsed_this_run={seconds:.1f}s approx_group_remaining={eta:.1f}s', flush=True)
        parts.append(path)
        write_json(args.out / 'progress.json', {'group': plan['name'], 'rows_completed': end,
                   'n_equations': n, 'updated_unix': time.time(), 'state': 'chunk_saved'})
    by_budget = {b: [] for b in plan['budgets']}
    for path in parts:
        payload = load_archive(path)
        for b in by_budget:
            prefix = f'b{b}__'
            by_budget[b].append({k[len(prefix):]: v for k, v in payload.items() if k.startswith(prefix)})
    hashes = {}; rows = []
    for b, blocks in by_budget.items():
        keys = set(blocks[0]); require(all(set(x) == keys for x in blocks), 'Chunk array schemas differ.')
        arr = {k: np.concatenate([x[k] for x in blocks], axis=0) for k in keys}
        require(ids_of(arr) == ids_of(inp['spec']), 'Chunk concatenation changed equation ordering.')
        if plan['kind'] == 'global_center' and b == inp['budget']:
            reference_check(args, inp, arr)
        name = f"{plan['name']}_b{b}"
        dest = args.out / 'predictions' / f'{name}.npz'
        save_npz_atomic(dest, arr)
        hashes[str(dest.relative_to(args.out))] = sha_file(dest)
        row = summarize_arrays(name, plan, b, arr, inp['budget'])
        rows.append(row)
        print(f"[RESULT] {name} success={row['success_count']}/{n} Nf={row['nf_total_mean']:.4f} Nd={row['nd_mean']:.4f}", flush=True)
    receipt = {'protocol_fingerprint': fp, 'plan': plan, 'summary': rows, 'hashes': hashes,
               'replay_seconds_this_invocation_NOT_latency': time.perf_counter()-started}
    write_json(marker, receipt)
    all_rows = []
    for p in sorted((args.out / 'groups').glob('*.json')):
        all_rows.extend(load_json(p)['summary'])
    write_csv(args.out / 'matched_runs.csv', all_rows)
    return receipt


def pack_results(out, include_all=False):
    # Chunks are server-side resume artifacts, not needed for review.
    out = Path(out); dest = out / 'results_to_share_stage3.zip'
    tmp = dest.with_suffix('.tmp')
    selected = set()
    if (out / 'report_index.json').is_file():
        selected = set(load_json(out / 'report_index.json').get('main_prediction_methods', []))
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p in (dest, tmp) or p.name.endswith('.tmp'):
                continue
            rel = p.relative_to(out)
            if rel.parts[0] == 'chunks' or p.name == '.run.lock':
                continue
            if rel.parts[0] == 'predictions' and not include_all:
                keep = (p.stem in selected or p.stem.startswith('global_center_') or
                        (p.stem.startswith('random_r') and p.stem.endswith('_b10')))
                if not keep:
                    continue
            z.write(p, str(rel))
    os.replace(tmp, dest)
    return dest


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / '.run.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'Another process is using this output: {args.out}')
    if args.mode in ('summary', 'pack'):
        if args.mode == 'summary':
            from stage3_report import finish
            finish(args.out)
        print('[SHARE]', pack_results(args.out, args.include_all_predictions), flush=True)
        return
    status_file = args.out / 'run_status.json'
    if status_file.is_file() and not args.resume:
        raise SystemExit('Output exists. Use --resume, or choose a different --out.')
    status = {'status': 'running', 'mode': args.mode, 'draw_id': args.draw, 'started_unix': time.time()}
    write_json(status_file, status)
    rc = 0
    try:
        env = environment()
        write_json(args.out / 'audit' / 'environment.json', env)
        inp = prepare(args)
        config = load_json(HERE / 'comparison_plan.json')
        repeats = config['full_random_repeats'] if args.mode == 'full' else config['smoke_random_repeats']
        plans = make_plans(config, inp['budget'], repeats)
        fp = protocol_record(args, inp, config, plans, env)
        if args.mode != 'inspect':
            with CountedRuntime(inp['ev']) as runtime:
                for j, plan in enumerate(plans, 1):
                    print(f'[PLAN {j}/{len(plans)}]', flush=True)
                    run_group(args, inp, plan, runtime, inp['bm'].safeguarded_newton, config, fp)
            from stage3_report import finish
            finish(args.out)
        status.update(status='ok', ended_unix=time.time(), protocol_fingerprint=fp,
                      completed_stage='input_checks_only' if args.mode == 'inspect' else 'all_comparisons_and_reports',
                      interpretation='diagnostic' if args.mode != 'full' else 'fixed_method_fresh_draw_matched_comparison')
    except BaseException as exc:
        rc = 130 if isinstance(exc, KeyboardInterrupt) else 1
        trace = traceback.format_exc(); print(trace, file=sys.stderr)
        (args.out / 'error_traceback.txt').write_text(trace, encoding='utf-8')
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc), ended_unix=time.time())
    finally:
        write_json(status_file, status)
        try:
            print('[SHARE]', pack_results(args.out, args.include_all_predictions), flush=True)
        except Exception as exc:
            print(f'[PACK FAILED] {exc}. Server result files remain in {args.out}', file=sys.stderr)
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
