"""Tables, run uncertainty, paired checks and descriptive Pareto frontiers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from matched_core import (COUNT_KEYS, ids_of, sha_file, wilson, write_csv, write_json)
from stage3_inputs import load_archive, load_json, require


def finite_q(a, q):
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if len(a) else None


def all_q(a, q):
    # Nearest-rank quantiles retain infinities and avoid inf-inf interpolation.
    a = np.where(np.isfinite(a), a, np.inf)
    i = min(len(a)-1, max(0, int(math.ceil(q*len(a)))-1))
    return float(np.sort(a)[i])


def summarize_arrays(name, plan, budget, a, frozen_budget):
    n = len(a['success']); success = int(np.sum(a['success']))
    low, high = wilson(success, n)
    role = ('frozen_primary' if plan['kind'] == 'global_center' and budget == frozen_budget
            else 'diagnostic_prefix_ablation' if plan['kind'] == 'global_center' else 'matched_baseline')
    r = {'method': name, 'kind': plan['kind'], 'role': role, 'budget': budget,
         'grid_points': plan.get('grid_points'), 'run_index': plan.get('run_index'),
         'draw_id': int(a['draw_id'][0]), 'generator_seed': int(a['generator_seed'][0]),
         'n': n, 'success_count': success, 'failure_count': n-success, 'success_rate': success/n,
         'wilson95_low': low, 'wilson95_high': high,
         'nf_total_mean': float(np.mean(a['nf_total_accounted'])),
         'nd_mean': float(np.mean(a['nd_requested'])), 'attempts_mean': float(np.mean(a['attempts'])),
         'nf_total_p90': float(np.percentile(a['nf_total_accounted'], 90)),
         'nf_total_max': int(np.max(a['nf_total_accounted'])),
         'residual_nonfinite_count': int(np.sum(~np.isfinite(a['residual']))),
         'residual_median_finite': finite_q(a['residual'], .5),
         'residual_p99_finite': finite_q(a['residual'], .99),
         'residual_p99_all_nearest_rank': (all_q(a['residual'], .99) if math.isfinite(all_q(a['residual'], .99)) else 'inf'),
         'residual_max_all': (float(np.max(a['residual'])) if np.isfinite(a['residual']).all() else 'inf'),
         'cost_scope': 'original-equation search + correction + independent final gate; global symbolic acquisition has zero f queries',
         'neural_inference_timing_measured': False,
         'training_seed_scope': 'single frozen trained model' if plan['kind'] == 'global_center' else 'not applicable'}
    for k in COUNT_KEYS:
        r[k + '_mean'] = float(np.mean(a[k]))
    for k in ('corrector_direct_f_requests', 'iterations_solver_reported', 'duplicate_seed_slots_in_budget',
              'duplicate_seed_slots_attempted', 'terminal_midpoint_attempted',
              'sampling_no_finite_valid_value_fallback'):
        r[k + '_mean'] = float(np.mean(a[k]))
    return r


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind='stable'); adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p)-rank)*float(p[idx]))
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_comparison(a, b, a_name, b_name, repeats, seed):
    from scipy.stats import binomtest
    require(ids_of(a) == ids_of(b), 'Paired comparison has different ID order.')
    require(np.array_equal(a['draw_id'], b['draw_id']), 'Paired comparison mixes fresh draws.')
    sa, sb = a['success'].astype(bool), b['success'].astype(bool)
    a_only = int(np.sum(sa & ~sb)); b_only = int(np.sum(~sa & sb)); discord = a_only+b_only
    pvalue = float(binomtest(b_only, discord, .5).pvalue) if discord else 1.0
    diffs = np.column_stack((sb.astype(float)-sa.astype(float),
                            b['nf_total_accounted'].astype(float)-a['nf_total_accounted'],
                            b['nd_requested'].astype(float)-a['nd_requested']))
    rng = np.random.Generator(np.random.PCG64(seed)); n = len(sa); means = []
    for start in range(0, repeats, 32):
        idx = rng.integers(0, n, size=(min(32, repeats-start), n))
        means.append(diffs[idx].mean(axis=1))
    boot = np.concatenate(means)
    r = {'method_A': a_name, 'method_B': b_name, 'difference_direction': 'B_minus_A', 'n': n,
         'A_only_success': a_only, 'B_only_success': b_only,
         'both_success': int(np.sum(sa & sb)), 'both_fail': int(np.sum(~sa & ~sb)),
         'mcnemar_exact_two_sided_p': pvalue, 'bootstrap_repeats': repeats,
         'inference_scope': 'paired equation bootstrap conditional on fixed trained model; not training-seed uncertainty',
         'ci_adjustment': 'pointwise bootstrap CIs; McNemar p-values separately Holm-adjusted across reported deterministic pairs'}
    for j, k in enumerate(('success_rate', 'nf_total', 'nd')):
        r[k + '_difference'] = float(diffs[:, j].mean())
        r[k + '_difference_ci95_low'] = float(np.quantile(boot[:, j], .025))
        r[k + '_difference_ci95_high'] = float(np.quantile(boot[:, j], .975))
    return r


def frontiers(rows):
    result = []
    for a in rows:
        def dominates(b, with_nd):
            weak = b['nf_total_mean'] <= a['nf_total_mean'] and b['success_rate'] >= a['success_rate']
            strict = b['nf_total_mean'] < a['nf_total_mean'] or b['success_rate'] > a['success_rate']
            if with_nd:
                weak = weak and b['nd_mean'] <= a['nd_mean']
                strict = strict or b['nd_mean'] < a['nd_mean']
            return weak and strict
        d2 = [b['method'] for b in rows if dominates(b, False)]
        d3 = [b['method'] for b in rows if dominates(b, True)]
        result.append({**a, 'nondominated_nf_success': not d2, 'nondominated_nf_nd_success': not d3,
                       'dominators_nf_success': '|'.join(d2), 'dominators_nf_nd_success': '|'.join(d3),
                       'interpretation': 'descriptive finite-benchmark frontier only; ignores statistical uncertainty and neural latency'})
    return result


def random_summary(rows):
    output = []
    for b in sorted({r['budget'] for r in rows}):
        rr = [r for r in rows if r['budget'] == b]
        def avg(k): return float(np.mean([r[k] for r in rr]))
        def sd(k): return float(np.std([r[k] for r in rr], ddof=1)) if len(rr) > 1 else None
        output.append({'method': f'random_uniform_b{b}', 'kind': 'random_mean', 'role': 'matched_baseline',
                       'budget': b, 'n_per_run': rr[0]['n'], 'n_runs': len(rr),
                       'success_rate': avg('success_rate'), 'success_rate_run_sd': sd('success_rate'),
                       'failure_count_run_mean': avg('failure_count'),
                       'nf_total_mean': avg('nf_total_mean'), 'nf_total_run_sd': sd('nf_total_mean'),
                       'nd_mean': avg('nd_mean'), 'nd_run_sd': sd('nd_mean'),
                       'attempts_mean': avg('attempts_mean'),
                       'ci_note': 'No binomial pooling over repeated equations; Wilson CI is provided for each run in matched_runs.csv. SD describes randomized-policy variability only.'})
    return output


def label(r):
    k, b, g = r['kind'], r['budget'], r.get('grid_points')
    if r.get('role') == 'frozen_primary': return f'Global-center verified rescue (B={b}, frozen)'
    if k == 'global_center': return f'Global center (B={b}, ablation)'
    if k == 'midpoint': return f'Midpoint offsets (B={b})' if b > 1 else 'Midpoint + Newton'
    if k == 'uniform_starts': return f'Uniform starts (B={b}, no scan)'
    if k == 'grid_best': return f'Grid best (G={g}) + Newton'
    if k == 'grid_ranked': return f'Grid ranked (G={g}, B={b})'
    if k == 'random_mean': return f'Random starts (B={b}, {r["n_runs"]} policies)'
    return r['method']


def write_paper_table(out, rows):
    formatted = []
    for r in rows:
        rnd = r['kind'] == 'random_mean'
        rate = f'{100*r["success_rate"]:.4f}'
        nf = f'{r["nf_total_mean"]:.4f}'; nd = f'{r["nd_mean"]:.4f}'
        if rnd:
            rate += f' +/- {100*r["success_rate_run_sd"]:.4f}'
            nf += f' +/- {r["nf_total_run_sd"]:.4f}'
            nd += f' +/- {r["nd_run_sd"]:.4f}'
            ci = 'runwise; see matched_runs.csv'
            fail = f'{r["failure_count_run_mean"]:.3f} (mean/run)'
        else:
            ci = f'{100*r["wilson95_low"]:.4f}--{100*r["wilson95_high"]:.4f}'
            fail = str(r['failure_count'])
        formatted.append({'method': label(r), 'success_percent': rate, 'Wilson_95_CI_percent': ci,
                          'failures': fail, 'complete_Nf': nf, 'Nd': nd, 'mean_attempts': f'{r["attempts_mean"]:.4f}'})
    write_csv(out / 'paper_table.csv', formatted)
    md = '| Method | Success (%) | Wilson 95% CI (%) | Failures | Complete Nf | Nd | Attempts |\n'
    md += '|---|---:|---|---:|---:|---:|---:|\n'
    md += '\n'.join('| ' + ' | '.join(str(v) for v in r.values()) + ' |' for r in formatted)
    md += '\n\nRandom rows show mean +/- sample SD across policies on the same equations, not a pooled binomial interval.\n'
    (out / 'paper_table.md').write_text(md, encoding='utf-8')
    def esc(s):
        return str(s).replace('\\', r'\textbackslash{}').replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('#', r'\#')
    lines = [r'\begin{tabular}{lrrrrrr}', r'\hline', r'Method & Success (\%) & Wilson 95\% CI (\%) & Failures & $N_f$ & $N_{f\prime}$ & Attempts \\', r'\hline']
    for r in formatted:
        lines.append(' & '.join(esc(r[k]).replace('+/-', r'$\pm$') for k in
                              ('method', 'success_percent', 'Wilson_95_CI_percent', 'failures', 'complete_Nf', 'Nd', 'mean_attempts')) + r' \\')
    lines += [r'\hline', r'\end{tabular}', '% Wilson intervals appear numerically in paper_table.csv and main_comparison.csv.']
    (out / 'paper_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def plot_results(out, deterministic, random_rows, frozen_method, draw_id):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir = out / 'figures'; figdir.mkdir(exist_ok=True)
    specs = [('global_center', 'Global-center prefix ablations', 'budget'),
             ('midpoint', 'Midpoint-centered offsets', 'budget'),
             ('uniform_starts', 'Uniform starts (no pre-scan)', 'budget'),
             ('grid_best', 'Full-domain grid best + Newton', 'grid_points'),
             ('grid_ranked', 'Residual-ranked 129-point grid', 'budget')]
    final = next(r for r in deterministic if r['method'] == frozen_method)
    for zoom in (False, True):
        fig, ax = plt.subplots(figsize=(12, 8))
        for kind, text, key in specs:
            rows = sorted([r for r in deterministic if r['kind'] == kind], key=lambda r: r[key])
            ax.plot([r['nf_total_mean'] for r in rows], [100*r['success_rate'] for r in rows],
                    marker='o', linestyle='--' if kind == 'global_center' else '-', label=text)
        if random_rows:
            rr = sorted(random_rows, key=lambda r: r['budget'])
            ax.errorbar([r['nf_total_mean'] for r in rr], [100*r['success_rate'] for r in rr],
                        xerr=[r['nf_total_run_sd'] for r in rr],
                        yerr=[100*r['success_rate_run_sd'] for r in rr],
                        marker='s', capsize=3, label=f'Random starts (mean +/- policy SD; {rr[0]["n_runs"]} runs)')
        ax.scatter([final['nf_total_mean']], [100*final['success_rate']], marker='*', s=220,
                   zorder=10, label=f'Frozen global-center B={final["budget"]}')
        ax.set_xscale('log'); ax.set_xlabel('Complete original-function evaluations per equation (Nf; log scale)')
        ax.set_ylabel('Original-equation verified success (%)')
        ax.set_ylim((95, 100.03) if zoom else (-1, 101))
        ax.set_title(f'Fresh R48 draw {draw_id}: same safeguarded Newton and residual gate')
        ax.grid(True, which='both', alpha=.25); ax.legend(loc='best', fontsize=8)
        fig.text(.5, .015, 'Nd is reported separately. Curves are descriptive, not a latency comparison or a new policy selection.',
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .035, 1, 1))
        name = 'success_vs_complete_nf' + ('_zoom' if zoom else '')
        fig.savefig(figdir / f'{name}.png', dpi=180); fig.savefig(figdir / f'{name}.svg')
        plt.close(fig)


def finish(out):
    out = Path(out); proto = load_json(out / 'protocol.json'); plans = proto['plans']
    rows = []; fingerprint = proto['fingerprint']
    for plan in plans:
        p = out / 'groups' / f'{plan["name"]}.json'
        require(p.is_file(), f'Cannot report incomplete run; missing group {plan["name"]}. Resume first.')
        m = load_json(p)
        require(m['protocol_fingerprint'] == fingerprint, 'Group fingerprint changed.')
        for rel, h in m['hashes'].items():
            require((out / rel).is_file() and sha_file(out / rel) == h, f'Corrupt completed result: {rel}')
        rows += m['summary']
    reference = load_json(out / 'audit' / 'stage2_reference_check.json')
    require(reference['status'] == 'pass', 'Stage-2 replay did not pass.')
    final_name = proto['frozen_primary_method']
    deterministic = [r for r in rows if r['kind'] != 'random']
    random_rows = random_summary([r for r in rows if r['kind'] == 'random'])
    write_csv(out / 'matched_runs.csv', rows); write_csv(out / 'random_repeat_summary.csv', random_rows)
    main_names = {final_name, 'global_center_b1', 'global_center_b9', 'midpoint_b1', 'midpoint_b9', 'midpoint_b10',
                  'uniform_starts_s9_b9', 'uniform_starts_s10_b10', 'grid_best_g129_b1', 'grid_ranked_g129_b9', 'grid_ranked_g129_b10'}
    primary = next(r for r in deterministic if r['method'] == final_name)
    main_rows = [primary] + [r for r in deterministic if r['method'] in main_names and r['method'] != final_name]
    main_rows += [r for r in random_rows if r['budget'] in (9, 10)]
    write_csv(out / 'main_comparison.csv', main_rows); write_paper_table(out, main_rows)
    write_json(out / 'report_index.json', {'main_prediction_methods': sorted(main_names),
                'frozen_method': final_name, 'method_selection_performed': False, 'draw_id': proto['draw_id']})
    def get(name): return load_archive(out / 'predictions' / f'{name}.npz')
    fam_rows = []; failures = []
    for r in rows:
        a = get(r['method'])
        for fam in np.unique(a['family_id']):
            mask = a['family_id'] == fam; n = int(mask.sum()); s = int(np.sum(a['success'][mask])); low, high = wilson(s, n)
            fam_rows.append({'method': r['method'], 'draw_id': r['draw_id'], 'family_id': str(fam),
                             'n': n, 'success_count': s, 'success_rate': s/n, 'wilson95_low': low, 'wilson95_high': high,
                             'nf_total_mean': float(np.mean(a['nf_total_accounted'][mask])),
                             'nd_mean': float(np.mean(a['nd_requested'][mask]))})
        if r['method'] in main_names or (r['kind'] == 'random' and r['budget'] == 10):
            ids = ids_of(a)
            for i in np.flatnonzero(~a['success']):
                failures.append({'method': r['method'], 'draw_id': r['draw_id'], 'generator_seed': r['generator_seed'],
                                 'equation_id': ids[i], 'family_id': str(a['family_id'][i]),
                                 'x_final': float(a['x_final'][i]), 'residual': float(a['residual'][i]),
                                 'attempts': int(a['attempts'][i]), 'nf_total': int(a['nf_total_accounted'][i]), 'nd': int(a['nd_requested'][i])})
    write_csv(out / 'per_family.csv', fam_rows); write_csv(out / 'failure_cases.csv', failures)
    count = proto['comparison_config']['full_bootstrap_repeats' if proto['mode'] == 'full' else 'smoke_bootstrap_repeats']
    seed = proto['comparison_config']['random_root_seed']
    pairs = [(r['method'], final_name) for r in main_rows if r['kind'] != 'random_mean' and r['method'] != final_name]
    for pair in [('midpoint_b1', 'global_center_b1'), ('midpoint_b9', 'global_center_b9')]:
        if pair not in pairs: pairs.append(pair)
    final_arr = get(final_name); pair_rows = []
    for j, (an, bn) in enumerate(pairs):
        print(f'[REPORT] paired {j+1}/{len(pairs)}: {an} -> {bn}', flush=True)
        pair_rows.append(paired_comparison(get(an), final_arr if bn == final_name else get(bn), an, bn, count, seed+j))
    adjusted = holm_adjust([r['mcnemar_exact_two_sided_p'] for r in pair_rows])
    for r, adj in zip(pair_rows, adjusted): r['mcnemar_p_holm_across_reported_pairs'] = float(adj)
    write_csv(out / 'paired_comparisons.csv', pair_rows)
    # Random comparisons remain per-policy; repeated equations are never pooled as independent observations.
    random_deltas = []
    for r in rows:
        if r['kind'] != 'random' or r['budget'] not in (9, 10): continue
        a = get(r['method']); sa = a['success'].astype(bool); sb = final_arr['success'].astype(bool)
        random_deltas.append({'random_method': r['method'], 'budget': r['budget'], 'run_index': r['run_index'],
            'difference_direction': 'frozen_minus_random', 'frozen_only_success': int(np.sum(sb & ~sa)),
            'random_only_success': int(np.sum(sa & ~sb)), 'both_fail': int(np.sum(~sa & ~sb)),
            'success_rate_difference': float(np.mean(sb.astype(float)-sa)),
            'nf_total_difference': float(np.mean(final_arr['nf_total_accounted']-a['nf_total_accounted'])),
            'note': 'Paired on the same equations; this row is one random policy, not independent neural retraining.'})
    write_csv(out / 'random_vs_frozen_per_run.csv', random_deltas)
    frontier = frontiers(deterministic+random_rows)
    write_csv(out / 'empirical_pareto.csv', frontier)
    plot_results(out, deterministic, random_rows, final_name, proto['draw_id'])
    print('\nFRESH-DRAW MATCHED COMPARISON (random rows are run means)', flush=True)
    for r in main_rows:
        print(f"{r['method']:30s} success={100*r['success_rate']:.5f}% Nf={r['nf_total_mean']:.4f} Nd={r['nd_mean']:.4f}", flush=True)
    print('[REPORT DONE]', out / 'main_comparison.csv', flush=True)
