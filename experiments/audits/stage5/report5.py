"""Report tolerance effects without selecting a new method or threshold."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from common5 import *


def report(args,cfg,mode):
    import pandas as pd
    base=args.out_root/mode;require((base/'sweep_complete.json').exists(),'Sweep incomplete')
    rows=[];fam=[];fail=[]
    for jd in sorted((base/'jobs').iterdir()):
        require((jd/'complete.json').exists(),f'Incomplete job {jd.name}')
        s=read_json(jd/'summary.json');rows.append(s);a=read_npz(jd/'predictions.npz')
        for f in np.unique(a['family_id']):
            m=a['family_id']==f
            fam.append({**{k:s[k] for k in ('method','role','training_seed','draw_id','tol')},'template_id':int(f),
                        'n':int(m.sum()),'success_count':int(a['success'][m].sum()),
                        'nf_mean':float(a['nf_total_accounted'][m].mean()),
                        'eta_pass_count':int(a['normalized_diagnostic_pass'][m].sum()),
                        'eta_unknown_count':int((~a['normalized_available'][m]).sum())})
        for i in np.flatnonzero(~a['success'].astype(bool)):
            fail.append({**{k:s[k] for k in ('method','role','training_seed','draw_id','tol')},
                         'equation_id':ids_of({'equation_id':a['equation_id'][i:i+1]})[0],
                         'source_row_index':int(a['source_row_index'][i]),'template_id':int(a['family_id'][i]),
                         'x_final':float(a['x_final'][i]),'residual':float(a['residual'][i]),
                         'eta':float(a['termwise_normalized_residual'][i]),
                         'normalized_diagnostic_pass':bool(a['normalized_diagnostic_pass'][i]),
                         'nf_total':int(a['nf_total_accounted'][i]),'attempts':int(a['attempts'][i]),
                         'final_clipped_atoms':int(a['final_clipped_atom_count'][i])})
    require(len(rows)==88,'Expected all88 jobs in report')
    dest=base/'reports';dest.mkdir(parents=True,exist_ok=True)
    write_csv(dest/'tolerance_results.csv',rows);write_csv(dest/'per_template.csv',fam);write_csv(dest/'failure_cases_all_tolerances.csv',fail)
    df=pd.DataFrame(rows);df=df.sort_values(['draw_id','method','tol'])
    cols=['method','draw_id','training_seed','tol','n','success_count','success_rate','wilson95_low','wilson95_high',
          'nf_total_accounted_mean','nd_requested_mean','attempts_mean','normalized_diagnostic_pass_count',
          'normalized_available_count','absolute_pass_normalized_fail_count','absolute_fail_normalized_pass_count',
          'final_clipped_equation_count','absolute_residual_nonfinite_count']
    df[cols].to_csv(dest/'paper_tolerance_table.csv',index=False)
    vs=[];overall=[];new=df[df.role=='independent_training']
    for (did,tol),g in new.groupby(['draw_id','tol']):
        require(len(g)==5,'Missing training seed from variability table')
        row={'draw_id':int(did),'tol':float(tol),'n_training_models':5}
        for k in ('success_rate','nf_total_accounted_mean','nd_requested_mean','attempts_mean'):
            row[k+'_mean']=float(g[k].mean());row[k+'_sd']=float(g[k].std(ddof=1))
        vs.append(row)
    for tol,g in new.groupby('tol'):
        means=g.groupby('training_seed')[['success_rate','nf_total_accounted_mean','nd_requested_mean','attempts_mean']].mean()
        require(len(means)==5 and len(g)==15,'Not a complete crossed design')
        row={'tol':float(tol),'unit':'one trained model averaged over three existing draws','n_training_models':5,
             'not_150000_independent_equations':True}
        for k in means.columns:row[k+'_mean']=float(means[k].mean());row[k+'_sd']=float(means[k].std(ddof=1))
        overall.append(row)
    write_csv(dest/'training_seed_variability_by_draw_tolerance.csv',vs)
    write_csv(dest/'training_seed_variability_overall.csv',overall)
    primary=df[(df.draw_id==0)&(df.role!='independent_training')]
    text=['# Tolerance sensitivity on existing fresh draw 0','',
          'Fixed centers/models/budget. Each tolerance is a new solver run from the same original seeds.',
          'Normalized pass is a diagnostic, NOT a redefinition of success.',
          '', '| Method | Absolute tolerance | Success (%) | Wilson 95% (%) | Nf | Nd | Normalized diagnostic pass (%) |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for _,r in primary.iterrows():
        text.append(f'| {r["method"]} | {r.tol:.0e} | {100*r.success_rate:.4f} | {100*r.wilson95_low:.4f}–{100*r.wilson95_high:.4f} | {r.nf_total_accounted_mean:.4f} | {r.nd_requested_mean:.4f} | {100*r.normalized_diagnostic_pass_count/r.n:.4f} |')
    (dest/'paper_tolerance_table.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    figs=base/'figures';figs.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for y,label,fn in [('success_rate','Original-equation verified success (%)','success_vs_tolerance'),
                       ('nf_total_accounted_mean','Mean online original-function evaluations','nf_vs_tolerance')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for name,g in primary.groupby('method'):
            g=g.sort_values('tol');yy=g[y].to_numpy()*(100 if y=='success_rate' else 1)
            ax.plot(g.tol,yy,marker='o',label=name)
        ax.set_xscale('log');ax.set_xlabel('Absolute residual tolerance');ax.set_ylabel(label)
        ax.grid(True,alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
        fig.savefig(figs/(fn+'.png'),dpi=180);fig.savefig(figs/(fn+'.svg'));plt.close(fig)
    ar=read_npz(base/'jobs'/job_name('reference_global_b10',0,1e-10)/'predictions.npz')
    x=ar['termwise_normalized_residual'];m=np.isfinite(x)
    fig,ax=plt.subplots(figsize=(7,4.5))
    if m.any():
        # Display floor is only for log plotting; stored values are unmodified.
        xx=np.sort(np.maximum(x[m],np.finfo(float).tiny))
        ax.step(xx,np.arange(1,len(xx)+1)/len(x),where='post')
    ax.set_xscale('log');ax.set_xlabel('Termwise normalized residual (zero floored for display only)')
    ax.set_ylabel('Fraction of all equations');ax.grid(True,alpha=.25);fig.tight_layout()
    fig.savefig(figs/'normalized_residual_cdf.png',dpi=180);fig.savefig(figs/'normalized_residual_cdf.svg');plt.close(fig)
    prec=base/'high_precision/complete.json'
    write_json(dest/'report_status.json',{'status':'ok','n_jobs':len(rows),'mode':mode,
        'precision_complete':prec.exists(),'protocol_sha256':cfg['protocol_sha256'],
        'online_timing_not_measured':True,'normalization_and_precision_are_offline':True})
    print('[REPORT] ',dest,flush=True)
