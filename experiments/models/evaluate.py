#!/usr/bin/env python3
"""Matched counted B=1/9/10 solves; one independent residual gate per prefix."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from common import (runtime,matched,load_eval,load_model,predict,device_of,write_json,write_csv,
                    digest,sha_file,code_hash,environment)

def baseline_centers(data):
    lo,hi=matched.valid_bounds(matched.numerical_spec(data),-48.,48.)
    raw=-np.asarray(data['affine_b'],float)/np.asarray(data['affine_a'],float)
    if not np.isfinite(raw).all():raise ValueError('Nonfinite affine center.')
    return dict(midpoint=(lo+hi)/2,affine_raw=raw,affine_rounded=np.rint(np.clip(raw,-64,64)))

def evaluate_centers(data,centers,budgets,tol,maxiter):
    ev,bm=runtime();spec=matched.numerical_spec(data)
    lo,hi=matched.valid_bounds(spec,-48.,48.)
    records={b:[] for b in budgets}
    # Numeric specification allow-list never includes targets or roots.
    with matched.CountedRuntime(ev) as rt:
        for i,c in enumerate(centers):
            row=matched.subset(spec,np.array([i]));meter=matched.Meter(row,lo[i],hi[i])
            snapshots=matched.ladder(rt,bm.safeguarded_newton,meter,
                          matched.offsets10(float(c),(lo[i]+hi[i])/2),budgets,tol,maxiter)
            for b,rec in snapshots.items():
                rec.update(equation_id=data['equation_id'][i],template_id=data['template_id'][i],initial_center=c)
                rec['nf_total_accounted']=rec['nf_search']+rec['nf_correction']+rec['nf_verification']
                if rec['nf_verification']!=1:raise AssertionError('Every prefix must have one final gate.')
                records[b].append(rec)
            if (i+1)%1000==0:print(f'solved {i+1}/{len(centers)}',flush=True)
    return {b:{k:np.array([r[k] for r in rows]) for k in rows[0]} for b,rows in records.items()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=4096);p.add_argument('--max-samples',type=int,default=0)
    p.add_argument('--budgets',default='1,9,10');p.add_argument('--tol',type=float,default=1e-10)
    p.add_argument('--maxiter',type=int,default=20);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();torch.set_num_threads(a.threads)
    budgets=sorted(set(map(int,a.budgets.split(','))))
    if not budgets or budgets[0]<1 or budgets[-1]>10:p.error('budgets must be 1..10')
    files=runtime()[0].discover_test_shards(str(a.data_dir.resolve()))
    sign=digest(dict(files={str(f):sha_file(f) for f in files},checkpoint=sha_file(a.checkpoint) if a.checkpoint else None,
                     budgets=budgets,tol=a.tol,maxiter=a.maxiter,batch_size=a.batch_size,limit=a.max_samples,code=code_hash()))
    marker=a.out_dir/'complete.json'
    if marker.exists():
        if json.loads(marker.read_text())['signature']!=sign:raise ValueError('Evaluation configuration changed; choose a new output.')
        print('[complete]',a.out_dir);return
    data,_=load_eval(a.data_dir,a.max_samples)
    if a.checkpoint:
        device=device_of(a.device);model,cfg=load_model(a.checkpoint,device)
        names={cfg['model']:predict(model,cfg,data,device,a.batch_size)}
        params=sum(x.numel() for x in model.parameters())
    else:names=baseline_centers(data);params=0
    a.out_dir.mkdir(parents=True,exist_ok=True)
    summaries=[];family=[]
    for name,centers in names.items():
        print(name,'n=',len(centers),'runtime=as-loaded',flush=True)
        predictions=evaluate_centers(data,centers,budgets,a.tol,a.maxiter)
        for b,payload in predictions.items():
            target=a.out_dir/f'{name}_b{b}.npz';tmp=target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**payload);tmp.replace(target)
            success=payload['success'].astype(bool);n=len(success);low,high=matched.wilson(int(success.sum()),n)
            row=dict(method=name,budget=b,n=n,successes=int(success.sum()),success_rate=float(success.mean()),
                     wilson95_low=low,wilson95_high=high,nf_mean=float(payload['nf_total_accounted'].mean()),
                     nd_mean=float(payload['nd_requested'].mean()),attempts_mean=float(payload['attempts'].mean()),
                     parameters=params)
            summaries.append(row)
            for t in np.unique(payload['template_id']):
                m=payload['template_id']==t
                family.append(dict(method=name,budget=b,template_id=int(t),n=int(m.sum()),
                              success_rate=float(success[m].mean()),nf_mean=float(payload['nf_total_accounted'][m].mean())))
    write_csv(a.out_dir/'summary.csv',summaries);write_csv(a.out_dir/'per_template.csv',family)
    write_json(marker,dict(signature=sign,n=len(data['equation_id']),files=files,
                  runtime='native program for converted shards; includes finite-difference function calls',
                  inference_batch_size=a.batch_size,checkpoint=str(a.checkpoint),environment=environment()))

if __name__=='__main__':main()
