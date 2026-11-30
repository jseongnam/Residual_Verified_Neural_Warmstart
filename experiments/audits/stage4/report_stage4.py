"""Training-seed uncertainty, separate from test-draw uncertainty.

The same equations are evaluated by multiple models; 5 x 3 x 10k does NOT
constitute 150k independent test equations. Wilson intervals remain per run/draw.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from stage4_common import *
from evaluate_stage4 import summarize_one

METRICS=('success_rate','nf_total_accounted_mean','nd_requested_mean','attempts_mean',
         'residual_p99_finite','failure_count')


def aggregate(rows):
    by_draw=[];by_seed=[]
    for did in DRAWS:
        rr=[r for r in rows if r['draw_id']==did]
        require(sorted(r['training_seed'] for r in rr)==SEEDS, 'Every draw needs all five fixed seeds')
        v={'draw_id':did,'n_training_runs':len(rr),'n_equations_per_run':rr[0]['n']}
        for k in METRICS:
            m,s=mean_sd([r[k] for r in rr]);v[k+'_mean_across_seeds']=m;v[k+'_sd_across_seeds']=s
            v[k+'_min_across_seeds']=min(r[k] for r in rr);v[k+'_max_across_seeds']=max(r[k] for r in rr)
        by_draw.append(v)
    for seed in SEEDS:
        rr=[r for r in rows if r['training_seed']==seed]
        require(sorted(r['draw_id'] for r in rr)==DRAWS,'Every seed needs all three draws')
        v={'training_seed':seed,'n_draws':len(rr)}
        for k in METRICS:
            m,s=mean_sd([r[k] for r in rr]);v[k+'_mean_across_draws']=m;v[k+'_sd_across_draws']=s
        by_seed.append(v)
    overall={'unit_for_training_variability':'one independently trained global model; sample SD, ddof=1, n=5',
             'draws_are_crossed_with_seeds':True,'reference_frozen_model_excluded_from_seed_statistics':True,
             'study_role':'prespecified fixed-protocol robustness, not new untouched-test method selection',
             'n_independent_training_runs':5,'n_test_draws':3,
             'no_binomial_ci_on_pooled_seed_equation_replays':True,
             'sd_not_standard_error':True}
    for k in METRICS:
        m,s=mean_sd([r[k+'_mean_across_draws'] for r in by_seed])
        overall[k+'_mean']=m;overall[k+'_sd_across_seed_means']=s
    return by_draw,by_seed,overall


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();p=load_protocol(a.root)
    require((a.root/'evaluation_complete.json').exists(),'Do not summarize an incomplete/selected subset of training seeds')
    rows=[];fam_rows=[];failures=[];training=[]
    for seed in SEEDS:
        tc=read_json(a.root/'training'/f'seed_{seed}'/'training_complete.json');training.append(tc)
        for d in p['fresh_draws']:
            did=d['draw_id'];rd=a.root/'evaluation'/f'seed_{seed}'/f'draw_{did}'
            c=read_json(rd/'complete.json');require(sha_file(rd/'predictions.npz')==c['predictions_sha256'],'Predictions changed')
            ar=read_npz(rd/'predictions.npz');row=summarize_one(ar,seed,did,d['generator_seed']);rows.append(row)
            for family in np.unique(ar['family_id']):
                mask=ar['family_id']==family
                z={k:v[mask] for k,v in ar.items()}
                r=summarize_one(z,seed,did,d['generator_seed']);r['family_id']=int(family);fam_rows.append(r)
            for i in np.flatnonzero(~ar['success']):
                failures.append({'training_seed':seed,'draw_id':did,'generator_seed':d['generator_seed'],
                    'equation_id':str(ar['equation_id'][i]),'family_id':int(ar['family_id'][i]),
                    'global_center':float(ar['global_center'][i]),'x_final':float(ar['x_final'][i]),
                    'residual':float(ar['residual'][i]),'nf_total':int(ar['nf_total_accounted'][i]),'attempts':int(ar['attempts'][i])})
    bd,bs,overall=aggregate(rows)
    out=a.root/'reports';out.mkdir(exist_ok=True)
    write_csv(out/'seed_draw_results.csv',rows)
    write_csv(out/'per_draw_seed_variability.csv',bd)
    write_csv(out/'per_seed_draw_summary.csv',bs)
    write_json(out/'overall_seed_variability.json',overall)
    write_csv(out/'training_summary.csv',training)
    write_csv(out/'per_family_seed_draw.csv',fam_rows)
    write_csv(out/'failure_cases.csv',failures)
    # Include the existing frozen reference separately; it is NOT replicate #6.
    refs=[]
    for d in p['fresh_draws']:
        rr=read_json(Path(p['stage2_root'])/f'evaluation/fresh_draw_{d["draw_id"]}_summary.json')
        refs.append({**rr,'role':'original frozen reference; excluded from new-training-seed averages'})
    write_csv(out/'original_reference_separate.csv',refs)
    lines=['# Independent global-training seed variability','',
           'Five newly initialized training runs; same original training corpus; fixed global top-1 and B=10.',
           'Existing fresh draws have already been evaluated. This is a fixed-protocol robustness analysis, not a new untouched test.',
           '', '| Draw | Training runs | Success mean ± SD (%) | Complete Nf mean ± SD | Nd mean ± SD |',
           '|---|---:|---:|---:|---:|']
    for r in bd:
        lines.append(f'| {r["draw_id"]} | 5 | {100*r["success_rate_mean_across_seeds"]:.4f} ± {100*r["success_rate_sd_across_seeds"]:.4f} | '
          f'{r["nf_total_accounted_mean_mean_across_seeds"]:.4f} ± {r["nf_total_accounted_mean_sd_across_seeds"]:.4f} | '
          f'{r["nd_requested_mean_mean_across_seeds"]:.4f} ± {r["nd_requested_mean_sd_across_seeds"]:.4f} |')
    lines+=['','SD is the sample SD across five training runs, NOT the standard error. '
       'Per-seed/per-draw Wilson intervals are in seed_draw_results.csv. Do not pool repeated model-equation evaluations as independent observations.']
    (out/'paper_seed_table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    write_json(out/'report_status.json',{'status':'ok','protocol_sha256':p['protocol_sha256'],'n_seed_draw_rows':len(rows)})

if __name__=='__main__':main()
