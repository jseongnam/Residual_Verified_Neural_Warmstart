"""Evaluate all five newly trained models with the SAME frozen B=10 policy.

No test-driven selection, no budget search, no model ranking for deployment.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import torch
from matched_core import (COUNT_KEYS,CountedRuntime,Meter,ladder,offsets10,subset,ids_of)
from stage3_inputs import prepare as prepare_draw
from stage4_common import *


def bind_cohort(root,p):
    rows=[]
    for seed in p['train_seeds']:
        d=root/'training'/f'seed_{seed}';c=read_json(d/'training_complete.json')
        require(c.get('status')=='ok' and c.get('smoke') is False,'Incomplete/scientific smoke run cannot enter cohort')
        require(c['protocol_sha256']==p['protocol_sha256'] and c['seed']==seed,'Training protocol/seed mismatch')
        require(sha_file(d/'best.pt')==c['best_checkpoint_sha256'],'Trained checkpoint changed')
        rows.append({**c,'checkpoint_path':str(d/'best.pt')})
    require(len({r['initial_state_sha256'] for r in rows})==len(rows),'Independent seeds share identical initial parameters')
    cohort={'protocol_sha256':p['protocol_sha256'],'members':rows,'reference_in_statistics':False}
    path=root/'trained_cohort.json'
    if path.exists():require(read_json(path)==cohort,'Cohort changed after evaluation began')
    else:write_json(path,cohort)
    return rows


def residual_stats(a):
    r=np.asarray(a,dtype=np.float64)
    f=r[np.isfinite(r)];allr=np.where(np.isfinite(r),r,np.inf)
    out={'residual_nonfinite_count':int((~np.isfinite(r)).sum()),
         'residual_max_all':float(np.max(allr)),
         'residual_max_finite':float(f.max()) if len(f) else None}
    for q,lab in [(.5,'median'),(.9,'p90'),(.99,'p99')]:
        out['residual_'+lab+'_finite']=float(np.quantile(f,q)) if len(f) else None
        # Nearest order statistic avoids inf interpolation turning into NaN.
        out['residual_'+lab+'_all']=float(np.quantile(allr,q,method='nearest'))
    return out


def summarize_one(arrays,seed,draw,gen_seed):
    n=len(arrays['success']);s=int(np.sum(arrays['success']));w=wilson(s,n)
    row={'training_seed':seed,'draw_id':draw,'generator_seed':gen_seed,'n':n,
         'success_count':s,'failure_count':n-s,'success_rate':s/n,'wilson95_low':w[0],'wilson95_high':w[1],
         'rescue_budget':10,'inference_top_k':1,'training_queries':25}
    for k in ('nf_total_accounted','nf_correction','nf_verification','nf_inside_derivative','nd_requested',
              'attempts','iterations_solver_reported'):
        x=np.asarray(arrays[k],dtype=np.float64)
        row[k+'_mean']=float(x.mean());row[k+'_p99']=float(np.quantile(x,.99))
    row.update(residual_stats(arrays['residual']))
    row['infinite_residuals_are_failures_not_dropped']=True
    return row


def evaluate_one(root,p,cohort_row,ctx,trainer,draw_record):
    seed=int(cohort_row['seed']);did=int(draw_record['draw_id']);n=len(ctx['center'])
    rd=root/'evaluation'/f'seed_{seed}'/f'draw_{did}';rd.mkdir(parents=True,exist_ok=True)
    job={'protocol_sha256':p['protocol_sha256'],'checkpoint_sha256':cohort_row['best_checkpoint_sha256'],
         'seed':seed,'draw_id':did,'draw_shards':draw_record['shards'],'policy_sha256':p['frozen_policy_record']['sha256']}
    if (rd/'job.json').exists():require(read_json(rd/'job.json')==job,'Evaluation job changed; no cache reuse')
    else:write_json(rd/'job.json',job)
    done=rd/'complete.json'
    if done.exists():
        c=read_json(done);require(c['predictions_sha256']==sha_file(rd/'predictions.npz'),'Evaluation output modified')
        require(c['job_sha256']==digest_json(job),'Stale result');return read_json(rd/'summary.json')
    for rec in draw_record['shards']:check_record(rec)
    spec=ctx['spec'];ids=np.asarray(spec['equation_id'])
    center_path=rd/'centers.npz'
    if not center_path.exists():
        t0=time.perf_counter()
        centers,nearest,backbone=ctx['ev'].predict_intervals(data=spec,
            checkpoint_path=cohort_row['checkpoint_path'],interval_module=trainer,
            device=torch.device(p['device']),requested_top_k=1,batch_size=p['inference_batch_size'])
        require(np.asarray(centers).shape==(n,1),'Wrong prediction shape')
        center=np.asarray(centers)[:,0].astype(np.float64)
        require(np.isfinite(center).all(),'Nonfinite global center')
        atomic_npz(center_path,equation_id=ids,global_center=center)
        write_json(rd/'inference_diagnostics.json',{'seconds':time.perf_counter()-t0,
            'scope':'uncontrolled checkpoint-loading + global-inference diagnostic; NOT end-to-end timing result'})
    cc=read_npz(center_path)
    require(np.array_equal(cc['equation_id'],ids),'Center ID order differs')
    center=cc['global_center'];require(center.shape==(n,),'Invalid center array')
    chunk=p['correction_chunk_size'];cp=rd/'chunks';cp.mkdir(exist_ok=True)
    pieces=[]
    with CountedRuntime(ctx['ev']) as rt:
        for start in range(0,n,chunk):
            stop=min(start+chunk,n);part=cp/f'rows_{start:06d}_{stop:06d}.npz'
            if part.exists():
                arr=read_npz(part);require(np.array_equal(arr['equation_id'],ids[start:stop]),'Cached chunk IDs differ')
                print(f'[REUSE] seed={seed} draw={did} {stop}/{n}',flush=True)
            else:
                recs=[]
                for i in range(start,stop):
                    rs=subset(spec,np.asarray([i],dtype=np.int64));meter=Meter(rs,ctx['lo'][i],ctx['hi'][i])
                    mid=(ctx['lo'][i]+ctx['hi'][i])/2
                    rec=ladder(rt,ctx['bm'].safeguarded_newton,meter,offsets10(float(center[i]),float(mid)),
                               [10],ctx['tol'],ctx['maxiter'])[10]
                    recs.append(rec)
                arr={k:np.asarray([r[k] for r in recs]) for k in recs[0]}
                arr['equation_id']=ids[start:stop];arr['global_center']=center[start:stop]
                arr['family_id']=ctx['family'][start:stop]
                arr['nf_proposal_accounted']=np.zeros(stop-start,dtype=np.int64)
                arr['nf_total_accounted']=arr['nf_search']+arr['nf_correction']+arr['nf_verification']
                atomic_npz(part,**arr)
                print(f'[EVAL] seed={seed} draw={did} {stop}/{n} chunk_success={int(arr["success"].sum())}/{stop-start}',flush=True)
            pieces.append(arr)
    keys=set(pieces[0]);require(all(set(x)==keys for x in pieces),'Chunk schema changed')
    arrays={k:np.concatenate([q[k] for q in pieces],axis=0) for k in keys}
    require(np.array_equal(arrays['equation_id'],ids),'Evaluation lost/reordered rows')
    arrays['training_seed']=np.full(n,seed,dtype=np.int64);arrays['draw_id']=np.full(n,did,dtype=np.int16)
    atomic_npz(rd/'predictions.npz',**arrays)
    row=summarize_one(arrays,seed,did,draw_record['generator_seed'])
    write_json(rd/'summary.json',row)
    write_json(done,{'status':'ok','job_sha256':digest_json(job),'predictions_sha256':sha_file(rd/'predictions.npz')})
    return row


def numerical_reference_check(ctx,out):
    # Recheck the numerical path only; reference model is not a sixth seed.
    ref=ctx['reference'];n=min(64,len(ctx['center']));keys=['x_final','residual','success','nf_correction','nf_verification','nd_requested','attempts']
    with CountedRuntime(ctx['ev']) as rt:
        for i in range(n):
            meter=Meter(subset(ctx['spec'],np.asarray([i])),ctx['lo'][i],ctx['hi'][i])
            rec=ladder(rt,ctx['bm'].safeguarded_newton,meter,offsets10(float(ctx['center'][i]),float((ctx['lo'][i]+ctx['hi'][i])/2)),[10],ctx['tol'],ctx['maxiter'])[10]
            for k in keys:
                require(np.array_equal(np.asarray(rec[k]),np.asarray(ref[k][i]),equal_nan=True),f'Reference numeric mismatch {k}, row={i}')
    write_json(out,{'status':'ok','n':n,'keys':keys,'scope':'existing Stage2 centers through unchanged numeric corrector'})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    p=load_protocol(a.root);configure_runtime(p)
    with lock(a.root/'.evaluation.lock'):
        members=bind_cohort(a.root,p);trainer=original_trainer(p);rows=[]
        for d in sorted(p['fresh_draws'],key=lambda x:x['draw_id']):
            did=int(d['draw_id']);dd=a.root/'draw_bindings'/f'draw_{did}'
            ctx=prepare_draw(SimpleNamespace(stage2_root=Path(p['stage2_root']),frozen_policy=Path(p['frozen_policy_record']['path']),
                project=Path(p['project']),evaluator=Path(p['sources']['evaluator']['path']),benchmark=Path(p['sources']['benchmark']['path']),
                draw=did,out=dd,mode='full',expected_n=d['n'],smoke_samples=64))
            require(ctx['budget']==10,'Policy changed');numerical_reference_check(ctx,dd/'numeric_reference_check.json')
            for member in members:
                rows.append(evaluate_one(a.root,p,member,ctx,trainer,d))
                write_csv(a.root/'seed_draw_results.csv',rows)
        require(len(rows)==len(SEEDS)*len(DRAWS),'Incomplete seed/draw matrix')
        write_json(a.root/'evaluation_complete.json',{'status':'ok','n_training_runs':len(SEEDS),'n_draws':len(DRAWS),
              'protocol_sha256':p['protocol_sha256'],'trained_cohort_sha256':sha_file(a.root/'trained_cohort.json')})

if __name__=='__main__':main()
