"""Independent initialization + unchanged source loss/model/loader/validation rule.

Only the outer orchestration adds epoch-boundary RNG/checkpoint bookkeeping.
No reference weight initialization; no rescue/test scores during fitting.
"""
from __future__ import annotations
import argparse
import itertools
import math
import os
from pathlib import Path
import time
import torch
from stage4_common import *


def make_scaler(enabled):
    try:return torch.amp.GradScaler('cuda',enabled=enabled)
    except (TypeError,AttributeError):return torch.cuda.amp.GradScaler(enabled=enabled)


def fit(p, seed, rd, smoke=False, stop_after_epoch=None):
    rd=Path(rd);rd.mkdir(parents=True,exist_ok=True)
    done=rd/'training_complete.json'
    if done.exists():
        d=read_json(done);require(d['protocol_sha256']==p['protocol_sha256'],'Run protocol changed')
        require(sha_file(rd/'best.pt')==d['best_checkpoint_sha256'],'Completed checkpoint changed')
        print('[SKIP COMPLETED]',seed,flush=True);return
    m=original_trainer(p);a=args_for_seed(p,seed,rd)
    if not smoke:
        for r in p['train_shards']+p['val_shards']:check_record(r)
    device=torch.device(p['device'])
    require(device.type=='cpu' or torch.cuda.is_available(),'CUDA is unavailable; no silent CPU fallback')
    m.seed_everything(seed)
    model=m.GlobalIntervalModel(a.model,a.top_k,a.num_ops,a.max_len,a.d_model).to(device)
    init_hash=state_hash(model.state_dict())
    require(init_hash!=p['reference_model_state_sha256'],'Initial weights unexpectedly equal reference trained weights')
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,
                     patience=max(2,a.patience//3),min_lr=1e-6)
    amp_enabled=device.type=='cuda' and not a.no_amp
    bf16=device.type=='cuda' and hasattr(torch.cuda,'is_bf16_supported') and torch.cuda.is_bf16_supported()
    amp_dtype=torch.bfloat16 if bf16 else torch.float16
    scaler_enabled=amp_enabled and amp_dtype==torch.float16
    scaler=make_scaler(scaler_enabled)
    start=1;history=[];best_score=-float('inf');stale=0;best=None;last=rd/'last.pt'
    if last.exists():
        c=torch.load(last,map_location='cpu',weights_only=False)
        require(c.get('stage4_protocol_sha256')==p['protocol_sha256'] and c.get('seed')==seed,'Resume protocol/seed mismatch')
        require(c['smoke']==smoke,'Cannot resume smoke checkpoint as full training')
        require(c['initial_state_sha256']==init_hash,'Initialization changed on resume')
        model.load_state_dict(c['model_state'],strict=True);optimizer.load_state_dict(c['optimizer_state'])
        scheduler.load_state_dict(c['scheduler_state']);scaler.load_state_dict(c['scaler_state'])
        start=int(c['epoch'])+1;history=c['history'];best_score=c['best_score'];stale=c['stale'];best=c['best']
        restore_rng(c['rng_state'])
        print(f'[RESUME] seed={seed} next_epoch={start} stale={stale} best={best_score:.8f}',flush=True)
    else:
        require(not(rd/'best.pt').exists(),'best.pt exists without resume state; do not continue from unknown initialization')
    write_json(rd/'training_identity.json',{'seed':seed,'initial_state_sha256':init_hash,
          'protocol_sha256':p['protocol_sha256'],'initialized_from_reference_checkpoint':False,
          'training_seed_replicate':True,'smoke':smoke,'amp_enabled':amp_enabled,'amp_dtype':str(amp_dtype),
          'device':str(device),'parameters':sum(t.numel() for t in model.parameters()),'args':vars(a)})
    epochs=1 if smoke else a.epochs
    train_files=[r['path'] for r in p['train_shards']]
    val_files=[r['path'] for r in p['val_shards']]
    if smoke:train_files=train_files[:1];val_files=val_files[:1]
    print(f'[TRAIN] seed={seed} smoke={smoke} epochs={epochs} batch={a.batch_size} workers={a.num_workers} AMP={amp_enabled}/{amp_dtype}',flush=True)
    for epoch in range(start,epochs+1):
        if stale>=a.patience:break
        model.train();started=time.perf_counter();total_n=0;sum_loss=0.
        loader=m.make_loader(train_files,'train',epoch,a,device)
        iterator=itertools.islice(loader,2) if smoke else loader
        for step,batch in enumerate(iterator,1):
            batch=m.move_batch(batch,device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp_enabled):
                pred_z,logits,nearest_z=model(batch['roles'],batch['ops'],batch['nums'],batch['token_mask'])
                loss,_=m.interval_set_loss(pred_z,logits,nearest_z,batch['target_centers'],batch['target_mask'],batch['nearest_center'],a.center_scale)
            require(bool(torch.isfinite(loss).item()),f'Nonfinite training loss at seed={seed}, epoch={epoch}, step={step}. No batch skipped.')
            if scaler_enabled:
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip)
                scaler.step(optimizer);scaler.update()
            else:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip);optimizer.step()
            n=batch['roles'].size(0);total_n+=n;sum_loss+=float(loss.detach())*n
            if step%50==0 or smoke:
                print(f'[seed={seed}] epoch={epoch:03d} step={step:04d} loss={sum_loss/total_n:.6f} lr={optimizer.param_groups[0]["lr"]:.3e}',flush=True)
        del iterator,loader
        require(total_n>0,'No training rows')
        vl=m.make_loader(val_files,'val',0,a,device)
        vi=itertools.islice(vl,2) if smoke else vl
        validation=m.evaluate(model,vi,device,a,amp_enabled,amp_dtype)
        del vi,vl
        require(validation.get('n',0)>0,'No validation rows')
        score=validation_score(validation);require(math.isfinite(score),'Nonfinite validation score')
        scheduler.step(score)
        improved=score>best_score+1e-7
        if improved:
            best_score=score;stale=0
            best={'model_state':cpu_state(model),'epoch':epoch,'metrics':validation,'score':score}
        else:stale+=1
        row={'epoch':epoch,'seconds':time.perf_counter()-started,'lr':optimizer.param_groups[0]['lr'],
             'train_loss':sum_loss/total_n,'train_rows':total_n,'val_score':score,'val':validation,'improved':improved,'stale':stale}
        history.append(row)
        # Single authoritative atomic epoch-boundary commit contains the best model,
        # optimizer/scheduler/scaler, RNG, history and early-stopping state.
        payload={'schema':'stage4_training_resume_v1','stage4_protocol_sha256':p['protocol_sha256'],
            'seed':seed,'smoke':smoke,'initial_state_sha256':init_hash,'epoch':epoch,
            'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),
            'scheduler_state':scheduler.state_dict(),'scaler_state':scaler.state_dict(),
            'rng_state':capture_rng(),'best_score':best_score,'stale':stale,'best':best,'history':history}
        m.atomic_torch_save(last,payload)
        write_json(rd/'history.json',history)
        print(f'[EPOCH END] seed={seed} epoch={epoch} val_score={score:.8f} best={best_score:.8f} stale={stale}/{a.patience} seconds={row["seconds"]:.1f}',flush=True)
        if stop_after_epoch is not None and epoch>=stop_after_epoch:
            print('[CONTROLLED INTERRUPTION] resume from last.pt',flush=True);return
    require(best is not None,'No finite validation checkpoint selected')
    # Export in the exact evaluator-compatible schema. This is selected only by val.
    bp={'schema':'global_interval_program_v1','model_state':best['model_state'],
        'epoch':best['epoch'],'args':vars(a),'metrics':best['metrics'],
        'stage4':{'protocol_sha256':p['protocol_sha256'],'seed':seed,'smoke':smoke,
                  'initial_state_sha256':init_hash,'selected_score':best['score'],
                  'selection_split':'original training corpus validation only'}}
    m.atomic_torch_save(rd/'best.pt',bp)
    write_json(rd/'training_complete.json',{'status':'ok','protocol_sha256':p['protocol_sha256'],'seed':seed,
         'smoke':smoke,'epochs_ran':len(history),'best_epoch':best['epoch'],'best_validation_score':best['score'],
         'best_checkpoint_sha256':sha_file(rd/'best.pt'),'initial_state_sha256':init_hash,
         'best_model_state_sha256':state_hash(best['model_state']),
         'committed_epoch_seconds_sum':sum(r['seconds'] for r in history),
         'timing_scope':'committed training+validation epochs; excludes interrupted discarded work and setup',
         'no_test_metrics_used_for_selection':True})
    print('[TRAIN COMPLETE]',seed,rd/'best.pt',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args();p=load_protocol(a.root);require(a.seed in SEEDS,'Seed is not in the fixed cohort')
    configure_runtime(p)
    require(os.environ.get('PYTHONHASHSEED')==str(a.seed),'Launch through run_stage4.sh so PYTHONHASHSEED is set BEFORE interpreter start')
    rd=a.root/('smoke_training' if a.smoke else 'training')/f'seed_{a.seed}'
    with lock(rd/'.train.lock'):
        try:fit(p,a.seed,rd,a.smoke)
        except BaseException as e:
            write_json(rd/'last_error.json',{'error':f'{type(e).__name__}: {e}','seed':a.seed,
                 'action':'Resume the same run; do not replace a failed scientific seed with a different seed.'});raise

if __name__=='__main__':main()
