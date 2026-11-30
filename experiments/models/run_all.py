#!/usr/bin/env python3
"""Generate/reuse data -> all model/seed runs -> matched solves -> timing -> report."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from common import ROOT,CORE,original,write_json,sha_file,digest,code_hash,environment,reject_gauge,runtime
from models import MODELS

def command(root,label,args):
    print('+', ' '.join(map(str,args)),flush=True)
    log=root/'logs'/f'{label}.log';log.parent.mkdir(parents=True,exist_ok=True)
    # Stream each line to console AND log, so long training does not appear stuck.
    env=os.environ.copy();env.setdefault('OMP_NUM_THREADS','1');env.setdefault('MKL_NUM_THREADS','1')
    with log.open('a',encoding='utf-8') as f:
        f.write('\nSTART '+time.strftime('%F %T')+'\n');f.flush()
        proc=subprocess.Popen(list(map(str,args)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1,env=env)
        for line in proc.stdout:
            print(line,end='',flush=True);f.write(line);f.flush()
        if proc.wait():raise RuntimeError(f'{label} failed. Inspect {log}; rerun the same command to resume.')

def prepare_generated(root,cfg):
    py=sys.executable;data=root/'data';distribution=cfg['distribution']
    generator=CORE/('generate_realworld_equation_testset.py' if distribution=='independent' else 'generate_root_conditioned.py')
    jobs=[('train',cfg['train_generator_seed'],cfg['train_per_shard'])]
    jobs += [(f'draw_{i}',s,cfg['test_per_shard']) for i,s in enumerate(cfg['test_generator_seeds'])]
    for label,seed,size in jobs:
        raw=data/(label+'_raw');prog=data/(label+'_program')
        expected=dict(generator_sha256=sha_file(generator),seed=seed,per_shard=size,num_shards=20,
                      max_abs_root=48.,independent_b_max=24. if distribution=='independent' else None)
        mark=raw/'r21_generation_complete.json'
        if not mark.exists():
            args=[py,generator,'--out-dir',raw,'--workers',cfg['generator_workers'],
                  '--num-shards',20,'--per-shard',size,'--seed',seed,'--max-abs-root',48.]
            if distribution=='independent':args+=['--independent-b-max',24.]
            command(root,'generate_'+label,args)
            write_json(mark,expected)
        elif json.loads(mark.read_text())!=expected:raise ValueError('Generation settings differ; use a new output root.')
        if not (prog/'conversion_manifest.json').exists():
            command(root,'convert_'+label,[py,ROOT/'vendor/convert_to_program_shards.py',
                '--input-dir',raw,'--output-dir',prog,'--core-dir',CORE])
    return data/'train_program',[data/f'draw_{i}_program' for i in range(len(cfg['test_generator_seeds']))]

def audit(train,draws,out):
    """Content fingerprints establish matched inputs, not algebraic independence."""
    splits=original.discover_shards(str(train));reject_gauge(train,sum(splits.values(),[]))
    nrows={};files=[];widths=set();maxop=21
    selections=list(splits.items())+[(f'draw_{i}_test',runtime()[0].discover_test_shards(str(d))) for i,d in enumerate(draws)]
    for label,paths in selections:
        nrows[label]=0
        for path in paths:
            path=Path(path)
            with np.load(path,allow_pickle=False) as z:
                missing=original.REQUIRED_KEYS-set(z.files)
                if missing:raise ValueError(f'{path}: missing fields {missing}. Supply converted program shards.')
                n=len(z['affine_a']);widths.add(z['program_op'].shape[1])
                if n<1:raise ValueError('Empty shard.')
                counts=z['program_node_count'].astype(int)
                if np.any(counts<1) or np.any(counts>z['program_op'].shape[1]):raise ValueError('Invalid program length.')
                active=np.arange(z['program_op'].shape[1])[None,:]<counts[:,None]
                if not np.isfinite(z['program_value'][active]).all():raise ValueError('Nonfinite active numeric input.')
                if not np.isfinite(z['affine_a']).all() or not np.isfinite(z['affine_b']).all() or np.any(z['affine_a']==0):
                    raise ValueError('Invalid affine coefficients.')
                if not np.asarray(z['target_mask'],bool).any(axis=1).all():raise ValueError('Empty target center set.')
                active_ops=z['program_op'][active]
                if np.any(active_ops<0) or np.any(active_ops>=22):
                    raise ValueError(f'{path}: active operator IDs must be within 0..21.')
                maxop=max(maxop,int(z['program_op'].max()));nrows[label]+=n
            files.append(dict(split=label,path=str(path.resolve()),sha256=sha_file(path),n=n))
    for d in draws:reject_gauge(d,runtime()[0].discover_test_shards(str(d)))
    if len(widths)!=1:raise ValueError('All shards must use the same padded program width.')
    split_hashes={key:{x['sha256'] for x in files if x['split']==key} for key,_ in selections}
    for key in split_hashes:
        if key!='train' and split_hashes['train']&split_hashes[key]:raise ValueError('A training shard is duplicated in another split.')
    fingerprint=digest(files)
    write_json(out,dict(fingerprint=fingerprint,rows=nrows,max_nodes=next(iter(widths)),num_ops=maxop+1,
                       files=files,overlap_check='Whole-file hashes only; not an algebraic or row-level overlap proof.'))
    print('DATA ROWS',json.dumps(nrows),flush=True)
    return fingerprint

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=ROOT/'configs/paper.json')
    p.add_argument('--out',type=Path)
    p.add_argument('--models',help='Comma-separated; default all five models.')
    p.add_argument('--seeds',help='Comma-separated training seeds.')
    p.add_argument('--device',default=None)
    p.add_argument('--data-root',type=Path,help='Existing affine study root containing data/independent_train_program and data/draw_0_program etc.')
    p.add_argument('--train-dir',type=Path);p.add_argument('--eval-dir',type=Path,action='append')
    p.add_argument('--distribution',choices=['independent','root_conditioned'])
    p.add_argument('--epochs',type=int);p.add_argument('--patience',type=int)
    p.add_argument('--batch-size',type=int)
    p.add_argument('--smoke',action='store_true');p.add_argument('--skip-timing',action='store_true')
    a=p.parse_args();cfg=json.loads(a.config.read_text());cfg['smoke']=a.smoke
    if a.models:cfg['models']=list(MODELS) if a.models=='all' else a.models.split(',')
    if a.seeds:cfg['seeds']=list(map(int,a.seeds.split(',')))
    if a.device:cfg['device']=a.device
    if a.distribution:cfg['distribution']=a.distribution
    if a.epochs:cfg['epochs']=a.epochs
    if a.patience:cfg['patience']=a.patience
    if a.batch_size:cfg['batch_size']=a.batch_size
    if a.skip_timing:cfg['timing']=False
    if len(set(cfg['models']))!=len(cfg['models']) or not set(cfg['models'])<=set(MODELS):p.error('Invalid/duplicate model list.')
    if len(set(cfg['seeds']))!=len(cfg['seeds']) or not cfg['seeds']:p.error('Invalid/duplicate seeds.')
    if 10 not in cfg['budgets']:p.error('Budget 10 is needed for the paired report.')
    if a.smoke:
        cfg.update(seeds=cfg['seeds'][:1],epochs=1,patience=1,batch_size=16,
                   train_per_shard=16,test_per_shard=8,generator_workers=1,
                   test_generator_seeds=cfg['test_generator_seeds'][:1],num_workers=0,
                   timing_samples=4,timing_repeats=1,timing_batches=[1,16],
                   bootstrap_repeats=50)
    out=(a.out or ROOT/('runs/r2_1_smoke' if a.smoke else 'runs/r2_1_paper')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if a.data_root:
        base=a.data_root.resolve();base=base/'data' if (base/'data').exists() else base
        train=base/'independent_train_program'
        draws=[base/f'draw_{i}_program' for i in range(len(cfg['test_generator_seeds']))]
        if cfg['distribution']!='independent':p.error('--data-root shorthand is for the independent corpus; use --train-dir/--eval-dir otherwise.')
    elif a.train_dir:
        if not a.eval_dir:p.error('--train-dir requires at least one --eval-dir.')
        train=a.train_dir.resolve();draws=[d.resolve() for d in a.eval_dir]
    else:
        if a.eval_dir:p.error('--eval-dir requires --train-dir.')
        train=out/'data/train_program';draws=[out/f'data/draw_{i}_program' for i in range(len(cfg['test_generator_seeds']))]
    cfg.update(train_dir=str(train),eval_dirs=list(map(str,draws)))
    resolved=out/'resolved_config.json'
    if resolved.exists() and json.loads(resolved.read_text())!=cfg:
        raise ValueError('Configuration differs from the existing run. Use a new --out path.')
    write_json(resolved,cfg)
    if not (a.data_root or a.train_dir):train,draws=prepare_generated(out,cfg)
    for d in [train]+draws:
        if not d.is_dir():raise FileNotFoundError(f'Missing data directory: {d}')
    fingerprint=audit(train,draws,out/'dataset_audit.json')
    write_json(out/'environment.json',dict(environment=environment(),code_sha256=code_hash(),smoke=a.smoke))
    py=sys.executable
    for model in cfg['models']:
        for seed in cfg['seeds']:
            run=out/f'training/{model}/seed_{seed}'
            command(out,f'train_{model}_{seed}',[py,ROOT/'train.py','--data-dir',train,'--out-dir',run,
                '--model',model,'--seed',seed,'--device',cfg['device'],'--epochs',cfg['epochs'],
                '--patience',cfg['patience'],'--batch-size',cfg['batch_size'],'--num-workers',cfg['num_workers'],
                '--lr',cfg['lr'],'--weight-decay',cfg['weight_decay'],'--top-k',cfg['top_k'],
                '--data-fingerprint',fingerprint])
    for i,data in enumerate(draws):
        dest=out/f'evaluation/draw_{i}'
        common=['--data-dir',data,'--device',cfg['device'],'--budgets',','.join(map(str,cfg['budgets'])),
                '--batch-size',cfg['inference_batch_size'],'--tol',cfg['tol'],'--maxiter',cfg['maxiter']]
        command(out,f'evaluate_baselines_{i}',[py,ROOT/'evaluate.py',*common,'--out-dir',dest/'baselines'])
        for model in cfg['models']:
            for seed in cfg['seeds']:
                ck=out/f'training/{model}/seed_{seed}/best.pt'
                command(out,f'evaluate_{model}_{seed}_{i}',[py,ROOT/'evaluate.py',*common,
                              '--checkpoint',ck,'--out-dir',dest/f'{model}_seed{seed}'])
    if cfg['timing']:
        common=['--data-dir',draws[0],'--device',cfg['device'],'--samples',cfg['timing_samples'],
                '--repeats',cfg['timing_repeats'],'--batches',','.join(map(str,cfg['timing_batches'])),
                '--tol',cfg['tol'],'--maxiter',cfg['maxiter']]
        command(out,'time_baselines',[py,ROOT/'benchmark_time.py',*common,'--out-dir',out/'timing/baselines'])
        for model in cfg['models']:
            for seed in cfg['seeds']:
                command(out,f'time_{model}_{seed}',[py,ROOT/'benchmark_time.py',*common,
                      '--checkpoint',out/f'training/{model}/seed_{seed}/best.pt',
                      '--out-dir',out/f'timing/{model}_seed{seed}'])
    command(out,'report',[py,ROOT/'report.py','--root',out,'--bootstrap-repeats',cfg['bootstrap_repeats']])
    write_json(out/'DONE.json',dict(smoke=a.smoke,models=cfg['models'],seeds=cfg['seeds'],
               report=str(out/'reports/model_comparison.csv'),data_fingerprint=fingerprint))
    print('DONE:',out/'reports/RESULTS.md',flush=True)

if __name__=='__main__':main()
