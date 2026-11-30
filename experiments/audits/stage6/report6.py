"""Descriptive timing reports. No speed/accuracy outcome is assumed in advance."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from common6 import *


def stat(values):
    a=np.asarray(values,float)
    require(len(a)>0 and np.isfinite(a).all(),'Empty/nonfinite timing')
    return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)) if len(a)>1 else None,
            'median':float(np.median(a)),'min':float(a.min()),'max':float(a.max())}


def read_complete(root,kind):
    rows=[]
    for f in sorted((root/kind).glob('*/complete.json')):
        d=load_json(f)
        matching_hash(f.parent/'outputs.npz',d['outputs_sha256'],'timed outputs')
        matching_hash(f.parent/'metrics.json',d['metrics_sha256'],'timed metrics')
        rows.append(load_json(f.parent/'metrics.json'))
    return rows


def summarize(root):
    p=load_json(root/'protocol.json')
    for k in ['check','warm','cold']:
        c=load_json(root/f'{k}_complete.json');require(c['protocol_sha256']==sha_file(root/'protocol.json'),k+' protocol changed')
    warm=read_complete(root,'warm');cold=read_complete(root,'cold')
    require(len(warm)==len(p['methods'])*len(p['batch_sizes'])*p['warm_repeats'],'Warm trials incomplete')
    require(len(cold)==len(p['methods'])*len(p['cold_sizes'])*p['cold_repeats'],'Cold trials incomplete')
    out=root/'reports';out.mkdir(exist_ok=True)
    warm_rows=[];qual_rows=[]
    for m in p['methods']:
        for B in p['batch_sizes']:
            trials=[r for r in warm if r['method']==m and r['batch_size']==B]
            require(len(trials)==p['warm_repeats'],'Warm cell missing')
            s=stat([r['ms_per_equation'] for r in trials]);request_ms=[1000*q['seconds'] for r in trials for q in r['requests'] if q['full_size_request']]
            row={'method':m,'batch_size':B,'n_equations_per_trial':trials[0]['n'],'timing_repeats':len(trials),
                 **{'warm_ms_per_equation_'+k:v for k,v in s.items()},
                 'full_size_request_p50_ms':float(np.quantile(request_ms,.5)) if request_ms else None,
                 'full_size_request_p95_ms':float(np.quantile(request_ms,.95)) if request_ms else None,
                 'full_size_request_p99_ms':float(np.quantile(request_ms,.99)) if request_ms else None,
                 'full_size_request_count':len(request_ms),'success_count_min':min(r['quality']['success_count'] for r in trials),
                 'success_count_max':max(r['quality']['success_count'] for r in trials),
                 'center_differences_from_stored_max':max((r['quality']['center_differences_from_stored'] or 0) for r in trials) if m=='global_b10' else None,
                 'repeat_variation_observed':any(r['same_condition_repeat_exact'] is False for r in trials),
                 'possible_gpu_contention_trials':sum(r['before']['possible_gpu_contention'] or r['after']['possible_gpu_contention'] for r in trials),
                 'n_sessions':len({r['session'] for r in trials}),'scope':p['warm_boundary']}
            warm_rows.append(row)
            for r in trials:
                qual_rows.append({'method':m,'batch_size':B,'repeat':r['repeat'],**{k:v for k,v in r['quality'].items() if k!='comparison_to_stored'},
                    'exact_output_equal_to_stored':r['quality']['comparison_to_stored']['all_equal'],
                    'source_trial':str(root/'warm'/f'{m}_B{B}_r{r["repeat"]:02d}')})
    cold_rows=[]
    cfields=['parent_process_to_ready_seconds','first_service_seconds','checkpoint_load_build_transfer_seconds','runtime_cuda_setup_seconds',
             'input_io_seconds','worker_pre_service_seconds','startup_excluding_input_io_seconds']
    for m in p['methods']:
        for n in p['cold_sizes']:
            tt=[r for r in cold if r['method']==m and r['n']==n]
            require(len(tt)==p['cold_repeats'],'Cold cell incomplete')
            row={'method':m,'request_equations':n,'repeats':len(tt),'process_cold_not_disk_cold':True}
            for k in cfields:
                for suffix,v in stat([r[k] for r in tt]).items():row[k+'_'+suffix]=v
            row['cold_parent_ms_per_equation_median']=1000*row['parent_process_to_ready_seconds_median']/n
            row['first_service_ms_per_equation_median']=1000*row['first_service_seconds_median']/n
            row['success_count_min']=min(r['quality']['success_count'] for r in tt);row['success_count_max']=max(r['quality']['success_count'] for r in tt)
            row['possible_gpu_contention_trials']=sum(r['telemetry_before']['possible_gpu_contention'] or r['telemetry_after']['possible_gpu_contention'] for r in tt)
            cold_rows.append(row)
    comparisons=[]
    for B in p['batch_sizes']:
        g=next(r for r in warm_rows if r['method']=='global_b10' and r['batch_size']==B)
        for b in [r for r in warm_rows if r['method']!='global_b10' and r['batch_size']==B]:
            gt,bt=g['warm_ms_per_equation_median'],b['warm_ms_per_equation_median']
            comparisons.append({'batch_size':B,'baseline':b['method'],'global_warm_ms_per_equation_median':gt,
                'baseline_warm_ms_per_equation_median':bt,'baseline_time_divided_by_global_time':bt/gt,
                'global_time_reduction_percent':100*(bt-gt)/bt,
                'global_success_count_min':g['success_count_min'],'baseline_success_count_min':b['success_count_min'],
                'interpretation':'positive reduction favors global, negative means global is slower; implementations/precision/hardware specific'})
    # Explicitly modeled amortization: do not relabel these as measured workloads.
    amort=[]
    gc=next(r for r in cold_rows if r['method']=='global_b10' and r['request_equations']==1)
    for g in [r for r in warm_rows if r['method']=='global_b10']:
        B=g['batch_size'];w=g['warm_ms_per_equation_median']
        for N in [1,10,100,1000,10000]:
            if N<B:continue
            amort.append({'N':N,'batch_size_rate_source':B,'measured_warm_ms_per_equation':w,
                'model_load_over_N_ms':1000*gc['checkpoint_load_build_transfer_seconds_median']/N,
                'estimated_load_plus_warm_ms_per_equation':w+1000*gc['checkpoint_load_build_transfer_seconds_median']/N,
                'estimated_process_startup_plus_warm_ms_per_equation':w+1000*gc['startup_excluding_input_io_seconds_median']/N,
                'type':'analytical amortization, NOT measured N-equation cold run; steady-state rate extrapolation; excludes disk input IO and queue delay'})
    write_csv(out/'warm_summary.csv',warm_rows);write_csv(out/'cold_summary.csv',cold_rows)
    write_csv(out/'latency_comparisons.csv',comparisons);write_csv(out/'batch_output_quality.csv',qual_rows)
    write_csv(out/'modeled_amortization.csv',amort)
    paper=['# Stage6 timing (descriptive, implementation-specific)','',
           'Warm values include CPU equation-to-prefix encoding, tokenization, transfers, network and exact numerical correction/gate.',
           'Cold = a fresh Python process, not flushed disk/GPU hardware cache. Timing repeats are not independent equation samples.','',
           '| Method | Batch | Warm ms/eq, median | Repeat SD | Success range |','|---|---:|---:|---:|---:|']
    for r in warm_rows:
        sd=r['warm_ms_per_equation_sd'];paper.append(f"| {r['method']} | {r['batch_size']} | {r['warm_ms_per_equation_median']:.6f} | {sd:.6f} | {r['success_count_min']}–{r['success_count_max']} / {r['n_equations_per_trial']} |")
    (out/'paper_timing_table.md').write_text('\n'.join(paper)+'\n',encoding='utf-8')
    write_csv(out/'paper_timing_table.csv',warm_rows)
    # Separate figures, no imposed color palette or styles.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=root/'figures';figdir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,5))
    for m in p['methods']:
        rs=[r for r in warm_rows if r['method']==m]
        ax.plot([r['batch_size'] for r in rs],[r['warm_ms_per_equation_median'] for r in rs],marker='o',label=m)
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xlabel('Equations per request / inference batch');ax.set_ylabel('Warm end-to-end ms per equation (median)')
    ax.grid(True,alpha=.3);ax.legend(fontsize=8);fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(figdir/f'warm_end_to_end_vs_batch.{ext}',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for m in p['methods']:
        rs=[r for r in cold_rows if r['method']==m]
        ax.plot([r['request_equations'] for r in rs],[r['cold_parent_ms_per_equation_median'] for r in rs],marker='o',label=m)
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Equations in first request');ax.set_ylabel('Fresh-process to ready ms / equation (median)')
    ax.grid(True,alpha=.3);ax.legend(fontsize=8);fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(figdir/f'process_cold_amortization.{ext}',dpi=160)
    plt.close(fig)
    flags={'status':'ok','protocol_sha256':sha_file(root/'protocol.json'),'warm_trials':len(warm),'cold_trials':len(cold),
        'batch_output_changes':any((r['center_differences_from_stored_max'] or 0)>0 for r in warm_rows),
        'gpu_contention_flagged':any(r['possible_gpu_contention_trials']>0 for r in warm_rows+cold_rows),
        'timing_repeats_are_not_training_seeds':True,'all_methods_reported_no_winner_selection':True}
    write_json(root/'reports_complete.json',flags)
    print('[REPORTS COMPLETE]',out,flush=True)
