"""Full solver reruns for tolerance sensitivity, not post-hoc thresholding."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from matched_core import CountedRuntime,Meter,ladder,offsets10,subset,safe_abs,wilson
from common5 import *
from diagnostics5 import diagnostics
from inputs5 import bind_draw,load_units,selected_rows


def schedule(unit,ctx,i,meter,runtime):
    mid=(meter.lo+meter.hi)/2;name=unit['name']
    if unit['role']!='deterministic_baseline':return offsets10(float(unit['center'][i]),mid)
    if name.startswith('midpoint'):return offsets10(mid,mid)
    if name.startswith('uniform'):
        s=np.linspace(meter.lo,meter.hi,10,dtype=np.float64)
        return s[np.argsort(np.abs(s-mid),kind='stable')]
    if name=='grid_ranked_g129_b10':
        xs=np.linspace(meter.lo,meter.hi,129,dtype=np.float64);meter.phase='search'
        with runtime.use(meter):
            try:ys=runtime.f(meter.spec,xs[None,:])[0]
            except Exception:ys=np.full(129,np.inf)
        scores=safe_abs(ys)
        return np.full(10,mid) if not np.isfinite(scores).any() else xs[np.argsort(scores,kind='stable')[:10]]
    raise IntegrityError(f'Unknown fixed baseline: {name}')


def solve_rows(ctx,unit,indices,tol,rt,solver=None):
    records=[]
    for i in indices:
        met=Meter(subset(ctx['spec'],np.asarray([i],np.int64)),ctx['lo'][i],ctx['hi'][i])
        seeds=schedule(unit,ctx,i,met,rt)
        r=ladder(rt,solver or ctx['bm'].safeguarded_newton,met,seeds,[unit['budget']],tol,ctx['maxiter'])[unit['budget']]
        records.append(r)
    a={k:np.asarray([r[k] for r in records]) for k in records[0]}
    a.update(equation_id=ctx['spec']['equation_id'][indices],family_id=ctx['family'][indices],
             source_row_index=indices,nf_proposal_accounted=np.zeros(len(indices),np.int64))
    if unit['center'] is not None:a['global_center']=unit['center'][indices]
    a['nf_total_accounted']=a['nf_search']+a['nf_correction']+a['nf_verification']
    return a


def summarize_job(meta,a):
    n=len(a['success']);s=int(a['success'].sum());w=wilson(s,n)
    r={**meta,'n':n,'success_count':s,'failure_count':n-s,'success_rate':s/n,
       'wilson95_low':w[0],'wilson95_high':w[1]}
    for k in ('nf_total_accounted','nf_search','nf_correction','nf_verification','nf_inside_derivative',
              'nd_requested','attempts','iterations_solver_reported'):
        r[k+'_mean']=float(np.mean(a[k]));r[k+'_p99']=float(np.quantile(a[k],.99))
    r.update(quantiles_with_failures(a['residual'],'absolute_residual'))
    r.update(quantiles_with_failures(a['termwise_normalized_residual'],'termwise_eta'))
    r.update(quantiles_with_failures(a['local_newton_correction_proxy'],'correction_proxy'))
    for k in ('normalized_available','normalized_diagnostic_pass','absolute_pass_normalized_fail',
              'absolute_fail_normalized_pass','final_atom_domain_invalid','correction_proxy_available'):
        r[k+'_count']=int(np.sum(a[k]))
    r['final_clipped_equation_count']=int(np.sum(a['final_clipped_atom_count']>0))
    r['absolute_pass_with_final_clipping']=int(np.sum(a['success']&(a['final_clipped_atom_count']>0)))
    r['normalized_pass_rate_all_rows']=float(np.mean(a['normalized_diagnostic_pass']))
    r['normalized_pass_is_diagnostic_not_solver_success']=True
    r['online_counts_exclude_offline_diagnostics']=True
    r['offline_term_decompositions']=int(a['diagnostic_term_decompositions'].sum())
    r['offline_derivative_queries']=int(a['diagnostic_derivative_requests'].sum())
    return r


def run_job(args,cfg,ctx,unit,indices,tol,mode):
    did=int(ctx['manifest']['draw_id']);name=job_name(unit['name'],did,tol)
    rd=args.out_root/mode/'jobs'/name;rd.mkdir(parents=True,exist_ok=True)
    meta={'method':unit['name'],'role':unit['role'],'training_seed':unit['training_seed'],
          'draw_id':did,'generator_seed':ctx['draw_seed'],'tol':tol,'budget':unit['budget']}
    freeze_json(rd/'job.json',{'protocol_sha256':cfg['protocol_sha256'],'mode':mode,'meta':meta,
        'input_prediction':unit['input_record'],'selected_rows':indices.tolist()})
    if (rd/'complete.json').exists():
        receipt=read_json(rd/'complete.json')
        for rel,h in receipt['hashes'].items():require(sha_file(rd/rel)==h,f'Completed output changed: {rd/rel}')
        print('[REUSE JOB]',name,flush=True);return read_json(rd/'summary.json')
    parts=[];checks=[]
    with CountedRuntime(ctx['ev']) as rt:
        for start in range(0,len(indices),args.chunk_size):
            ix=indices[start:start+args.chunk_size];cp=rd/'chunks'/f'rows_{start:06d}_{start+len(ix):06d}.npz'
            if verified_file(cp):
                a=read_npz(cp);require(eq(a['source_row_index'],ix),'Cached row alignment differs')
                print(f'[REUSE CHUNK] {name} {start+len(ix)}/{len(indices)}',flush=True)
            else:
                a=solve_rows(ctx,unit,ix,tol,rt)
                if tol==1e-10:check_replay(a,unit['reference'],ix,name)
                # Temporarily restore source functions for explicit, analysis-only df.
                # original df has no nested f in source-kind0 (required by binding).
                class DiagEV:
                    evaluate_derivative=staticmethod(rt.old_df)
                ds=diagnostics(subset(ctx['spec'],ix),a['x_final'],a['residual'],a['success'],tol,
                               ctx['lo'][ix],ctx['hi'][ix],DiagEV)
                a.update(ds);atomic_npz(cp,a);stamp(cp)
                print(f'[SWEEP] {name} {start+len(ix)}/{len(indices)} chunk_success={int(a["success"].sum())}/{len(ix)}',flush=True)
            if tol==1e-10:check_replay(a,unit['reference'],ix,name)
            parts.append(a)
    keys=set(parts[0]);require(all(set(q)==keys for q in parts),'Chunk fields differ')
    arrays={k:np.concatenate([q[k] for q in parts]) for k in keys}
    atomic_npz(rd/'predictions.npz',arrays);stamp(rd/'predictions.npz')
    summary=summarize_job(meta,arrays);write_json(rd/'summary.json',summary)
    if tol==1e-10:
        write_json(rd/'reference_check.json',{'status':'pass','n':len(indices),'compared_keys':list(COMPARE_KEYS),
                                            'numeric_rule':'exact equality, including NaNs; source Stage2/3/4 unchanged'})
    write_json(rd/'complete.json',{'status':'ok','hashes':{f:sha_file(rd/f) for f in ('predictions.npz','summary.json')}})
    return read_json(rd/'summary.json')


def run_sweep(args,p,cfg,mode):
    rows=[]
    for did in DRAWS:
        ctx=bind_draw(args,p,did);units=load_units(args,p,ctx,did);ix=selected_rows(ctx,mode,args.smoke_n)
        # All base-tolerance comparisons first; do not continue sensitivity for
        # any unit whose unchanged solve fails reference equality.
        for tol in TOLS:
            for unit in units:
                print(f'\n[JOB] draw={did} method={unit["name"]} tol={tol:g} n={len(ix)}',flush=True)
                row=run_job(args,cfg,ctx,unit,ix,tol,mode);rows.append(row)
                write_csv(args.out_root/mode/'tolerance_summary.csv',rows)
    require(len(rows)==88,'Missing fixed method/draw/tolerance evaluations')
    write_json(args.out_root/mode/'sweep_complete.json',{'status':'ok','n_jobs':len(rows),
        'protocol_sha256':cfg['protocol_sha256'],'mode':mode,'research_result':mode=='full'})
    return rows
