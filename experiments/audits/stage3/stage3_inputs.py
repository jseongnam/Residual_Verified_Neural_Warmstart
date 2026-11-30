"""Read-only binding to the actual Stage-2 policy, draw and numerical runtime."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np
from matched_core import (COUNT_KEYS, IntegrityError, accepted, array_hash, ids_of,
                          import_path, numerical_spec, sha_file, subset,
                          valid_bounds, write_json)


def load_json(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'Required input does not exist: {p}')
    return json.loads(p.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def matching_hash(path, expected, label):
    require(isinstance(expected, str) and len(expected) == 64, f'{label}: missing SHA-256')
    actual = sha_file(path)
    require(actual == expected, f'{label} changed since Stage 2: {path}\nexpected={expected}\nactual={actual}')
    return actual


def load_archive(path):
    with np.load(path, allow_pickle=False) as z:
        # Materialize each NPZ member once, never reopen it inside an equation loop.
        return {k: z[k] for k in z.files}


def align_reference(reference, target_ids):
    ids = ids_of(reference)
    require(len(ids) == len(set(ids)), 'Duplicate equation_id in Stage-2 predictions.')
    require(len(target_ids) == len(set(target_ids)), 'Duplicate equation_id in selected test data.')
    require(set(ids) == set(target_ids), 'Stage-2 archive and test split have different ID sets.')
    lookup = {v: i for i, v in enumerate(ids)}
    idx = np.asarray([lookup[v] for v in target_ids], dtype=np.int64)
    n = len(ids)
    for k, a in reference.items():
        require(a.ndim >= 1 and a.shape[0] == n, f'Stage-2 prediction field {k} is not row-aligned: {a.shape}')
    return {k: a[idx] for k, a in reference.items()}


def check_reference_summary(ref, summary):
    n = len(ref['success'])
    require(int(summary['n']) == n, 'Stage-2 summary row count mismatch.')
    require(int(summary['success_count']) == int(np.sum(ref['success'])), 'Stage-2 summary success count mismatch.')
    for k, label in [('nf_total_accounted', 'nf_total_mean'),
                     ('nf_correction', 'nf_correction_mean'),
                     ('nf_verification', 'nf_verification_mean'),
                     ('nd_requested', 'nd_requested_mean'),
                     ('attempts', 'attempts_mean')]:
        require(np.isclose(np.mean(ref[k]), float(summary[label]), rtol=1e-12, atol=1e-12),
                f'Stage-2 array/summary disagreement: {k}')


def environment():
    versions = {}
    for k in ('numpy', 'scipy', 'torch', 'matplotlib', 'pandas', 'statsmodels'):
        try:
            versions[k] = importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:
            versions[k] = None
    return {'python': sys.version, 'executable': sys.executable,
            'platform': platform.platform(), 'packages': versions,
            'thread_settings': {k: os.environ.get(k) for k in
                               ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
            'timing_scope': 'CPU numerical replay with saved global centers; NOT end-to-end neural latency'}


def source_record(paths, out):
    records = []
    archive = out / 'audit' / 'server_sources.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for i, path in enumerate(dict.fromkeys(Path(p).resolve() for p in paths)):
            require(path.is_file(), f'Source dependency missing: {path}')
            r = {'path': str(path), 'sha256': sha_file(path)}
            records.append(r)
            z.write(path, f'{i:02d}_{path.name}')
    write_json(out / 'audit' / 'source_manifest.json', records)
    return records


def prepare(args):
    root = args.stage2_root
    evdir, gendir = root / 'evaluation', root / 'generated'
    final_path = evdir / 'final_evaluation_manifest.json'
    fm = load_json(final_path)
    gp = gendir / 'fresh_generation_manifest.json'
    matching_hash(gp, fm['generation_manifest_sha256'], 'generation manifest')
    gm = load_json(gp)
    require(gm.get('historical_generator_verified_by_exact_reproduction') is True,
            'Stage-2 historical reproduction is not recorded as passed.')
    require(gm.get('all_draws_generated_before_any_evaluation') is True,
            'Stage-2 generation record is incomplete.')
    policy_path = (args.frozen_policy or Path(fm['frozen_policy'])).expanduser().resolve()
    matching_hash(policy_path, fm['frozen_policy_sha256'], 'frozen policy')
    policy = load_json(policy_path)
    require(policy.get('global_requested_top_k') == 1, 'Frozen global top-k is not 1.')
    require(policy.get('no_local_representation') is True and policy.get('no_local_neural_regressor') is True,
            'Policy is not the simplified global-center method.')
    budget = int(policy['selected_budget'])
    require(budget in (1, 2, 4, 8, 9, 10), f'Unexpected frozen budget: {budget}')
    tol, maxiter = float(policy['tol']), int(policy['maxiter'])
    domain = list(map(float, policy['domain']))
    require(tol > 0 and maxiter >= 1 and len(domain) == 2 and domain[0] < domain[1],
            'Invalid frozen numerical protocol.')
    expected_order = ['center', 'center+0.25', 'center-0.25', 'center+0.5', 'center-0.5',
                      'center+1', 'center-1', 'center+2', 'center-2', 'midpoint']
    require(policy.get('rescue_seed_order') == expected_order, 'Frozen rescue order differs from the Stage-2 ladder.')

    matches = [d for d in gm['draws'] if int(d['draw_id']) == args.draw]
    require(len(matches) == 1, f'Generation manifest has no unique draw {args.draw}.')
    draw = matches[0]
    data_dir = gendir / Path(draw['directory']).name
    require(data_dir.is_dir(), f'Fresh draw directory missing: {data_dir}')
    dataset_meta_path = data_dir / 'manifest.json'
    dataset_meta = load_json(dataset_meta_path)
    require(dataset_meta.get('schema') == draw['manifest_schema'], 'Fresh corpus schema mismatch.')
    shards = []
    for s in (18, 19):
        found = sorted(data_dir.glob(f'test_shard_{s:02d}_*.npz'))
        require(len(found) == 1, f'Expected exactly one test shard {s}: {found}')
        shards += found
    shard_records = [{'path': str(p), 'sha256': sha_file(p)} for p in shards]

    evaluator = args.evaluator or args.project / 'predict/evaluate_program_global_local_pipeline.py'
    benchmark = args.benchmark or args.project / 'predict/benchmark_classical_root_baselines.py'
    evaluator = evaluator.expanduser().resolve(); benchmark = benchmark.expanduser().resolve()
    matching_hash(evaluator, fm['evaluator_sha256'], 'original-equation evaluator')
    matching_hash(benchmark, fm['benchmark_sha256'], 'safeguarded Newton source')
    # Force the intended project dependencies, not stale shell overrides.
    os.environ['PROJECT_ROOT'] = str(args.project)
    paths = {'BASE_EVALUATOR': args.project / 'predict/evaluate_global_local_pipeline.py',
             'EXPRESSION_RUNTIME': args.project / 'complex_training/expression_program.py',
             'COMPLEX_RUNTIME': args.project / 'predict/complex_equation_runtime.py'}
    for k, p in paths.items():
        os.environ[k] = str(p)
    ev = import_path(evaluator, 'stage3_exact_evaluator')
    bm = import_path(benchmark, 'stage3_same_safeguarded_newton')
    require(callable(getattr(bm, 'safeguarded_newton', None)), 'Newton function missing.')
    dependencies = [evaluator, benchmark]
    for key in ('base', 'expr', 'complex_runtime'):
        obj = getattr(ev, key, None)
        if obj is not None and getattr(obj, '__file__', None):
            dependencies.append(Path(obj.__file__))
    sources = source_record(dependencies, args.out)
    data = ev.load_test_data([str(p) for p in shards], max_samples=0)
    ids = ids_of(data); n = len(ids)
    require(n == int(draw['test_rows']) == args.expected_n, f'Expected {args.expected_n} test rows; actual={n}.')
    require(hashlib.sha256('\n'.join(ids).encode()).hexdigest() == draw['test_equation_ids_sha256'],
            'Test ID-order digest differs from generation manifest. IDs are only within-draw keys.')
    spec = numerical_spec(data)
    lo, hi = valid_bounds(spec, *domain)

    rp = evdir / f'fresh_draw_{args.draw}_predictions.npz'
    reference = align_reference(load_archive(rp), ids)
    needed = set(COUNT_KEYS) | {'global_center', 'x_final', 'residual', 'success',
                              'solver_residual', 'nf_proposal_accounted', 'nf_total_accounted',
                              'selected_budget', 'attempts', 'iterations_solver_reported'}
    require(needed <= set(reference), f'Missing Stage-2 fields: {sorted(needed-set(reference))}')
    require(np.all(reference['selected_budget'] == budget), 'Reference budget differs from frozen policy.')
    center = np.asarray(reference['global_center'], dtype=np.float64)
    require(center.shape == (n,) and np.isfinite(center).all(), 'Invalid saved global centers.')
    require(np.all(reference['nf_proposal_accounted'] == 0), 'Unexpected proposal function cost for global centers.')
    require(np.array_equal(reference['nf_total_accounted'], reference['nf_search'] + reference['nf_correction'] + reference['nf_verification']),
            'Stage-2 total cost is inconsistent with its components.')
    require(np.array_equal(accepted(reference['x_final'], reference['residual'], lo, hi, tol), reference['success'].astype(bool)),
            'Stage-2 success flags are inconsistent with the recorded residual/domain gate.')
    summary_path = evdir / f'fresh_draw_{args.draw}_summary.json'
    summary = load_json(summary_path)
    require(int(summary['draw_id']) == args.draw and int(summary['generator_seed']) == int(draw['seed']),
            'Summary draw/seed mismatch.')
    check_reference_summary(reference, summary)
    fam = np.asarray(data.get('template_id', np.full(n, -1)))
    require(fam.shape == (n,), 'Invalid template_id array.')

    # Subsampling is by a fixed hash of within-draw ID, not success or residual.
    if args.mode == 'smoke':
        k = min(args.smoke_samples, n)
        order = sorted(range(n), key=lambda i: hashlib.sha256(f"stage3-smoke:{args.draw}:{ids[i]}".encode()).digest())
        idx = np.sort(np.asarray(order[:k], dtype=np.int64))
    else:
        idx = np.arange(n, dtype=np.int64)
    src_counts = {str(k): int(v) for k, v in zip(*np.unique(data.get('program_source_kind', np.zeros(n, dtype=int)), return_counts=True))}
    unique, counts = np.unique(fam, return_counts=True)
    manifest = {'schema': 'stage3_fresh_draw_binding_v1', 'draw_id': args.draw, 'generator_seed': int(draw['seed']),
                'n_full': n, 'n_selected': len(idx), 'selected_indices': idx.tolist(),
                'dataset_schema': dataset_meta.get('schema'), 'template_count': len(unique),
                'template_counts': {str(k): int(v) for k, v in zip(unique, counts)},
                'template_names': {str(t['id']): t.get('key', '') for t in dataset_meta.get('templates', [])},
                'program_source_kind_counts': src_counts, 'shards': shard_records,
                'generation_manifest_sha256': sha_file(gp), 'stage2_evaluation_manifest_sha256': sha_file(final_path),
                'reference_archive': str(rp), 'reference_archive_sha256': sha_file(rp),
                'reference_summary_sha256': sha_file(summary_path), 'frozen_policy': str(policy_path),
                'frozen_policy_sha256': sha_file(policy_path), 'selected_budget': budget,
                'center_values_sha256': array_hash(center), 'source_files': sources,
                'equation_id_scope': 'dataset-local only: pair using draw_id + generator_seed + equation_id',
                'proposal_Nf_basis': 'zero exact f queries for symbolic global center acquisition; neural time not measured',
                'freeze_scope': 'reuse existing Stage-2 policy; no method, model or budget selection',
                'known_limitations': ['ID hash is not a cross-draw content identity proof.',
                                      'This experiment does not independently certify the training-set overlap or physical realism of the corpus.',
                                      'Dataset family interpretation must follow its manifest, not the name R48.']}
    write_json(args.out / 'audit' / 'input_manifest.json', manifest)
    write_json(args.out / 'audit' / 'frozen_policy_copy.json', policy)
    write_json(args.out / 'audit' / 'stage2_reference_summary.json', summary)
    print(f'[INPUT] draw={args.draw} seed={draw["seed"]} schema={dataset_meta.get("schema")} n={n} selected={len(idx)}', flush=True)
    print(f'[FROZEN] global_top_k=1 B={budget} tol={tol:g} maxiter={maxiter} domain={domain}', flush=True)
    print(f'[REFERENCE] success={summary["success_count"]}/{n} Nf={summary["nf_total_mean"]:.4f} Nd={summary["nd_requested_mean"]:.4f}', flush=True)
    return {'ev': ev, 'bm': bm, 'spec': subset(spec, idx), 'center': center[idx],
            'lo': lo[idx], 'hi': hi[idx], 'family': fam[idx],
            'reference': {k: v[idx] for k, v in reference.items()},
            'manifest': manifest, 'policy': policy, 'budget': budget, 'tol': tol, 'maxiter': maxiter,
            'draw_seed': int(draw['seed']), 'idx': idx, 'full_summary': summary}
