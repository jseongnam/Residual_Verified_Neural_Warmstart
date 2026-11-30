#!/usr/bin/env python3
"""Warm resident-model timing, without function-count instrumentation.

Times include tokenization, CPU/GPU copies, network, top-1 decoding and CPU
correction plus an independent residual call. Disk I/O/model loading excluded.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from common import (runtime,matched,load_eval,load_model,predict,device_of,sync,
                    write_csv,write_json,digest,sha_file,code_hash,environment)
from evaluate import baseline_centers

def batch_baseline(name,data,batch):
    """Use the same request partition as neural proposals, including batch one."""
    values=[]
    for start in range(0,len(data['equation_id']),batch):
        sl=slice(start,start+batch)
        if name=='midpoint':
            lo=np.maximum(np.asarray(data['valid_x_lo'])[sl],-48.)
            hi=np.minimum(np.asarray(data['valid_x_hi'])[sl],48.)
            c=(lo+hi)/2
        else:
            c=-np.asarray(data['affine_b'],float)[sl]/np.asarray(data['affine_a'],float)[sl]
            if name=='affine_rounded':c=np.rint(np.clip(c,-64,64))
        values.append(c)
    return np.concatenate(values)

def plain_solve(data,centers,budget,tol,maxiter):
    ev,bm=runtime();spec=matched.numerical_spec(data)
    lo,hi=matched.valid_bounds(spec,-48.,48.)
    flags=[];points=[]
    for i,c in enumerate(centers):
        row=matched.subset(spec,np.array([i]))
        class Function:
            def f(self,x):return float(ev.evaluate_equation(row,np.array([x],dtype=float))[0])
            def df(self,x):return float(ev.evaluate_derivative(row,np.array([x],dtype=float))[0])
        fn=Function();x_best=float(np.clip(c,lo[i],hi[i]));r_best=np.inf
        for seed in matched.offsets10(c,(lo[i]+hi[i])/2)[:budget]:
            x,r,_=bm.safeguarded_newton(fn,float(np.clip(seed,lo[i],hi[i])),lo[i],hi[i],tol,maxiter)
            r=float(r) if np.isfinite(r) else np.inf
            if r<r_best:x_best,r_best=float(x),r
            if matched.accepted(x_best,r_best,lo[i],hi[i],tol):break
        try:r=abs(fn.f(x_best))
        except Exception:r=np.inf
        flags.append(bool(matched.accepted(x_best,r,lo[i],hi[i],tol)));points.append(x_best)
    return np.array(flags),np.array(points)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--device',default='cuda')
    p.add_argument('--samples',type=int,default=500);p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--batches',default='1,256,4096');p.add_argument('--warmups',type=int,default=2)
    p.add_argument('--tol',type=float,default=1e-10);p.add_argument('--maxiter',type=int,default=20)
    p.add_argument('--threads',type=int,default=1);a=p.parse_args();torch.set_num_threads(a.threads)
    batches=sorted(set(map(int,a.batches.split(','))))
    if a.samples<1 or a.repeats<1 or min(batches)<1:p.error('Positive timing sizes required.')
    files=runtime()[0].discover_test_shards(str(a.data_dir.resolve()))
    signature=digest(dict(files={str(f):sha_file(f) for f in files},args=vars(a),
                     checkpoint=sha_file(a.checkpoint) if a.checkpoint else None,code=code_hash()))
    marker=a.out_dir/'complete.json'
    if marker.exists():
        if json.loads(marker.read_text())['signature']!=signature:raise ValueError('Timing configuration changed.')
        print('[complete]',a.out_dir);return
    data,_=load_eval(a.data_dir,a.samples);n=len(data['equation_id'])
    if a.checkpoint:
        device=device_of(a.device);model,cfg=load_model(a.checkpoint,device)
        names=[cfg['model']];params=sum(x.numel() for x in model.parameters())
    else:device=torch.device('cpu');names=['midpoint','affine_raw','affine_rounded'];params=0
    records=[];raw=[]
    for name in names:
        reference=None
        for batch in sorted(batches,reverse=True):
            def propose():
                if a.checkpoint:return predict(model,cfg,data,device,batch)
                return batch_baseline(name,data,batch)
            for _ in range(a.warmups):propose();sync(device)
            centers=propose();flags,points=plain_solve(data,centers,10,a.tol,a.maxiter)
            if reference is None:reference=(centers.copy(),flags.copy())
            changed=int(np.sum(centers!=reference[0]));success_changed=int(np.sum(flags!=reference[1]))
            # One complete solve warms the common CPU numerical path as well.
            proposal=[];total=[]
            for rep in range(a.repeats):
                sync(device);t=time.perf_counter();c=propose();sync(device)
                infer=time.perf_counter()-t
                f,x=plain_solve(data,c,10,a.tol,a.maxiter);sync(device)
                elapsed=time.perf_counter()-t
                if not np.array_equal(c,centers) or not np.array_equal(f,flags):
                    raise RuntimeError('Same-condition timing repeats changed outputs; inspect before reporting.')
                proposal.append(infer*1000/n);total.append(elapsed*1000/n)
                raw.append(dict(method=name,batch_size=batch,repeat=rep,n=n,
                                proposal_ms_per_equation=proposal[-1],end_to_end_ms_per_equation=total[-1]))
            records.append(dict(method=name,batch_size=batch,effective_max_batch_size=min(batch,n),
                requests_per_trial=int(np.ceil(n/batch)),n=n,parameters=params,repeats=a.repeats,
                proposal_ms_per_equation=float(np.median(proposal)),
                end_to_end_ms_per_equation=float(np.median(total)),
                trial_mean_sd_ms=float(np.std(total,ddof=1)) if len(total)>1 else 0.,
                success_rate=float(flags.mean()),changed_centers_vs_largest_batch=changed,
                changed_successes_vs_largest_batch=success_changed))
            print(name,'batch',batch,'e2e_ms/eq',np.median(total),flush=True)
    write_csv(a.out_dir/'timing.csv',records);write_csv(a.out_dir/'raw_trials.csv',raw)
    write_json(marker,dict(signature=signature,environment=environment(),
        boundary='Warm: equation arrays in CPU memory through independent final residual gate; no disk, model load, networking or batching wait.',
        precision='FP32 model; original float64 numerical runtime',sample_selection='first N test rows; timing only, not full-test reliability',
        function_count_instrumentation=False))

if __name__=='__main__':main()
