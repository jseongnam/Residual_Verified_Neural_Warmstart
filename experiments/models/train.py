#!/usr/bin/env python3
"""One fixed-protocol model/seed run, with restartable last.pt and best.pt."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
import numpy as np
import torch
from common import (original, make_model, write_json, load_torch, device_of,
                    code_hash, digest, environment, reject_gauge,fast_batch_metrics)
from models import MODELS

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--device',default='cuda')
    p.add_argument('--epochs',type=int,default=1000)
    p.add_argument('--patience',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=2048)
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--top-k',type=int,default=25)
    p.add_argument('--data-fingerprint',required=True)
    p.add_argument('--token-dim',type=int,default=32)
    p.add_argument('--hidden-dim',type=int,default=64)
    p.add_argument('--mlp-hidden',type=int,default=256)
    a=p.parse_args()
    original.batch_metrics=fast_batch_metrics
    if a.token_dim%4: p.error('--token-dim must be divisible by 4 for hybrid.')
    if a.epochs<1 or a.patience<1 or a.batch_size<1: p.error('Positive limits required.')
    torch.set_num_threads(a.threads); device=device_of(a.device)
    original.seed_everything(a.seed)
    shards=original.discover_shards(str(a.data_dir))
    reject_gauge(a.data_dir,[f for v in shards.values() for f in v])
    max_nodes,num_ops=original.verify_keys(shards['train'][0])
    cfg=dict(model=a.model,top_k=a.top_k,d_model=160,num_ops=max(22,num_ops),
             max_nodes=max_nodes,max_len=max_nodes+3,center_scale=8.0,max_decode_center=64.0,
             token_dim=a.token_dim,hidden_dim=a.hidden_dim,mlp_hidden=a.mlp_hidden)
    settings=vars(a).copy(); settings.pop('out_dir'); settings.pop('data_dir')
    signature=digest(dict(settings=settings,model=cfg,code=code_hash()))
    out=a.out_dir;out.mkdir(parents=True,exist_ok=True)
    done=out/'summary.json'
    if done.exists():
        summary=json.loads(done.read_text())
        if summary['signature']!=signature: raise ValueError('Run configuration changed. Choose a new --out-dir.')
        print('[complete]',out,flush=True);return
    model=make_model(cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,
                                      patience=max(2,a.patience//3),min_lr=1e-6)
    loader_args=SimpleNamespace(batch_size=a.batch_size,num_workers=a.num_workers,seed=a.seed,
                         mask_affine=False,center_scale=8.0,max_decode_center=64.0)
    start=1;best=-float('inf');stale=0;history=[];total_seconds=0.
    if (out/'last.pt').exists():
        ck=load_torch(out/'last.pt')
        if ck['signature']!=signature: raise ValueError('Resume signature mismatch; use a fresh output directory.')
        model.load_state_dict(ck['model_state']);optimizer.load_state_dict(ck['optimizer_state'])
        scheduler.load_state_dict(ck['scheduler_state'])
        start=ck['epoch']+1;best=ck['best_score'];stale=ck['stale'];history=ck['history']
        total_seconds=ck['total_seconds']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng'])
        torch.set_rng_state(ck['torch_rng'])
        if device.type=='cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        print('[resume] epoch',start,flush=True)
    parameters=sum(x.numel() for x in model.parameters())
    print(a.model,'seed',a.seed,'parameters',parameters,'device',device,'FP32',flush=True)
    # FP32 for every architecture avoids model-dependent AMP/cuDNN policies.
    for epoch in range(start,a.epochs+1):
        if stale>=a.patience:break
        started=time.perf_counter();model.train();loss_sum=0.;n=0
        loader=original.make_loader(shards['train'],'train',epoch,loader_args,device)
        for step,batch in enumerate(loader,1):
            batch=original.move_batch(batch,device);optimizer.zero_grad(set_to_none=True)
            z,h,near=model(batch['roles'],batch['ops'],batch['nums'],batch['token_mask'])
            loss,_=original.interval_set_loss(z,h,near,batch['target_centers'],batch['target_mask'],
                                              batch['nearest_center'],8.)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at epoch {epoch} step {step}')
            loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(gn):raise FloatingPointError('Nonfinite gradient.')
            optimizer.step();size=len(z);n+=size;loss_sum+=float(loss.detach())*size
            if step%50==0:print(f'epoch={epoch} step={step} train_loss={loss_sum/n:.6f}',flush=True)
        if not n:raise ValueError('Empty training data.')
        val=original.evaluate(model,original.make_loader(shards['val'],'val',0,loader_args,device),
                              device,loader_args,False,torch.float16)
        if not val.get('n'):raise ValueError('Empty validation data.')
        score=val['top5_hit']+.25*val['target_recall25']-1e-4*val['mean_min_center_distance']
        if not np.isfinite(score):raise FloatingPointError('Nonfinite validation score.')
        scheduler.step(score);improved=score>best
        if improved:best=score;stale=0
        else:stale+=1
        seconds=time.perf_counter()-started;total_seconds+=seconds
        row=dict(epoch=epoch,seconds=seconds,train_loss=loss_sum/n,val_score=score,
                 lr=optimizer.param_groups[0]['lr'],validation=val)
        history.append(row)
        ck=dict(schema='r21_models_v1',model_config=cfg,model_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),scheduler_state=scheduler.state_dict(),
                epoch=epoch,best_score=best,stale=stale,history=history,signature=signature,
                total_seconds=total_seconds,python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
                data_fingerprint=a.data_fingerprint,settings=settings)
        if improved:original.atomic_torch_save(out/'best.pt',ck)
        original.atomic_torch_save(out/'last.pt',ck)
        write_json(out/'history.json',history)
        print(f'epoch={epoch} val_score={score:.6f} best={best:.6f} stale={stale} seconds={seconds:.1f}',flush=True)
    best_ck=load_torch(out/'best.pt')
    write_json(done,dict(signature=signature,model=a.model,seed=a.seed,model_config=cfg,
                 parameters=parameters,best_epoch=best_ck['epoch'],best_val_score=best,
                 epochs_completed=len(history),training_seconds=total_seconds,
                 data_fingerprint=a.data_fingerprint,environment=environment(),
                 precision='FP32',checkpoint_selection='validation top5_hit + .25 recall25 - 1e-4 min_distance',
                 internal_test_used=False))
    print('DONE',done,flush=True)

if __name__=='__main__':main()
