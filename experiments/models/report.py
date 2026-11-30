#!/usr/bin/env python3
"""Summarize across draws within seeds, then across training seeds; paired tests."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from common import write_csv,write_json

def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def bootstrap(diff,repeats,rng):
    means=[];n=len(diff)
    for start in range(0,repeats,100):
        k=min(100,repeats-start)
        means.extend(diff[rng.integers(0,n,size=(k,n))].mean(1))
    return [float(v) for v in np.quantile(means,[.025,.975])]

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--bootstrap-repeats',type=int,default=2000)
    a=p.parse_args();root=a.root;cfg=json.loads((root/'resolved_config.json').read_text())
    models=cfg['models'];seeds=cfg['seeds'];draws=range(len(cfg['eval_dirs']))
    long=[];perseed=[];overall=[];paired=[]
    for draw in draws:
        base=root/f'evaluation/draw_{draw}/baselines'
        for row in read_csv(base/'summary.csv'):long.append(dict(draw=draw,seed='',**row))
        for model in models:
            for seed in seeds:
                for row in read_csv(root/f'evaluation/draw_{draw}/{model}_seed{seed}/summary.csv'):
                    long.append(dict(draw=draw,seed=seed,**row))
    budgets=sorted({int(r['budget']) for r in long})
    for method in ['midpoint','affine_raw','affine_rounded']+models:
        for budget in budgets:
            rows=[r for r in long if r['method']==method and int(r['budget'])==budget]
            seedkeys=seeds if method in models else ['']
            summaries=[]
            for seed in seedkeys:
                rr=[r for r in rows if r['seed']==seed]
                x=dict(method=method,budget=budget,seed=seed,n_draws=len(rr),
                       mean_success_rate=float(np.mean([float(r['success_rate']) for r in rr])),
                       mean_nf=float(np.mean([float(r['nf_mean']) for r in rr])),
                       mean_nd=float(np.mean([float(r['nd_mean']) for r in rr])),parameters=int(rr[0]['parameters']))
                summaries.append(x);perseed.append(x)
            sd=lambda k:float(np.std([x[k] for x in summaries],ddof=1)) if len(summaries)>1 else ''
            overall.append(dict(method=method,budget=budget,n_training_seeds=len(seeds) if method in models else 0,
                mean_success_rate=float(np.mean([x['mean_success_rate'] for x in summaries])),
                training_seed_sd_success=sd('mean_success_rate'),
                mean_nf=float(np.mean([x['mean_nf'] for x in summaries])),training_seed_sd_nf=sd('mean_nf'),
                mean_nd=float(np.mean([x['mean_nd'] for x in summaries])),parameters=summaries[0]['parameters']))
    rng=np.random.default_rng(912021)
    for draw in draws:
        base=root/f'evaluation/draw_{draw}/baselines/affine_rounded_b10.npz'
        with np.load(base,allow_pickle=False) as z:aff={k:z[k] for k in z.files}
        for model in models:
            for seed in seeds:
                path=root/f'evaluation/draw_{draw}/{model}_seed{seed}/{model}_b10.npz'
                with np.load(path,allow_pickle=False) as z:pred={k:z[k] for k in z.files}
                refs=[('affine_rounded',aff)]
                if model!='transformer' and 'transformer' in models:
                    pp=root/f'evaluation/draw_{draw}/transformer_seed{seed}/transformer_b10.npz'
                    with np.load(pp,allow_pickle=False) as z:refs.append(('transformer', {k:z[k] for k in z.files}))
                for refname,ref in refs:
                    if not np.array_equal(pred['equation_id'],ref['equation_id']):raise ValueError('Paired equation order mismatch.')
                    diff=pred['nf_total_accounted'].astype(float)-ref['nf_total_accounted']
                    ci=bootstrap(diff,a.bootstrap_repeats,rng)
                    s=pred['success'].astype(bool);r=ref['success'].astype(bool)
                    won=int(np.sum(s&~r));lost=int(np.sum(~s&r));discord=won+lost
                    pv=float(binomtest(won,discord,.5).pvalue) if discord else 1.
                    paired.append(dict(draw=draw,model=model,seed=seed,reference=refname,budget=10,n=len(s),
                       delta_nf=float(diff.mean()),delta_nf_ci95_low=ci[0],delta_nf_ci95_high=ci[1],
                       relative_nf_reduction=1-float(pred['nf_total_accounted'].mean()/ref['nf_total_accounted'].mean()),
                       model_only_success=won,reference_only_success=lost,mcnemar_p=pv,
                       interval_scope='pointwise conditional on this seed and draw'))
    # Holm across every success comparison emitted by this report.
    order=np.argsort([r['mcnemar_p'] for r in paired]);previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,min(1.,(len(order)-rank)*paired[i]['mcnemar_p']))
        paired[i]['mcnemar_holm_p']=previous
    out=root/'reports';write_csv(out/'per_seed_draw.csv',long);write_csv(out/'per_seed.csv',perseed)
    write_csv(out/'model_comparison.csv',overall);write_csv(out/'paired_b10.csv',paired)
    times=[]
    for path in sorted((root/'timing').glob('*/timing.csv')):
        for row in read_csv(path):times.append(dict(run=path.parent.name,**row))
    if times:
        write_csv(out/'timing_all.csv',times)
        agg=[]
        for method in sorted({r['method'] for r in times}):
            for batch in sorted({int(r['batch_size']) for r in times if r['method']==method}):
                rr=[r for r in times if r['method']==method and int(r['batch_size'])==batch]
                agg.append(dict(method=method,batch_size=batch,n_runs=len(rr),
                    proposal_ms_per_equation=float(np.mean([float(r['proposal_ms_per_equation']) for r in rr])),
                    end_to_end_ms_per_equation=float(np.mean([float(r['end_to_end_ms_per_equation']) for r in rr])),
                    aggregation='mean across run-wise medians of trial mean ms/equation'))
        write_csv(out/'timing_comparison.csv',agg)
    text=['# R2-1 model comparison','',
          'Neural means average draws within each training seed, then average seeds. SD is between training seeds.',
          'Baselines are evaluated once per draw. Repeated equations across models are not independent binomial samples.',
          'Bootstrap cost intervals are pointwise and conditional, not simultaneous intervals or intervals over new training seeds.',
          'Success-test Holm family: all model/reference/seed/draw comparisons in paired_b10.csv.',
          'Timing is warm resident-model timing on the first N equations of draw 0, not cold-start latency.', '',
          '| Method | Parameters | Success (%) | Mean Nf | Seed SD Nf |',
          '|---|---:|---:|---:|---:|']
    for r in overall:
        if r['budget']==10:
            sd=r['training_seed_sd_nf'];sd='—' if sd=='' else f'{sd:.4f}'
            text.append(f"| {r['method']} | {r['parameters']} | {100*r['mean_success_rate']:.4f} | {r['mean_nf']:.4f} | {sd} |")
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n')
    write_json(out/'complete.json',dict(models=models,seeds=seeds,n_draws=len(cfg['eval_dirs']),bootstrap_repeats=a.bootstrap_repeats))
    print('DONE',out/'model_comparison.csv')

if __name__=='__main__':main()
