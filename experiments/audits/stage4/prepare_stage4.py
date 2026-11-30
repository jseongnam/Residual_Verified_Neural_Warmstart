"""Read reference checkpoint settings and bind train/val data before any new fit."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import re
import time
import zipfile
import numpy as np
from matched_core import import_path
from stage4_common import *


def shard_num(p):
    m=re.search(r'shard[_-]?(\d+)',Path(p).name)
    require(m is not None,f'Unrecognized shard: {p}')
    return int(m.group(1))


def inspect_training_files(paths, h, label):
    records=[]; fps=set(); within=0; rows=0
    for i,path in enumerate(paths):
        arrays=read_npz(path)
        require(REQUIRED<=set(arrays), f'{path}: original trainer keys missing: {sorted(REQUIRED-set(arrays))}. '
                'Do not substitute the 28-template R48 evaluation corpus for training data.')
        n=len(arrays['affine_a']);require(n>0,f'Empty shard {path}')
        require(all(np.asarray(arrays[k]).ndim>=1 and len(arrays[k])==n for k in REQUIRED),f'{path}: row mismatch')
        require(arrays['program_op'].shape[1]==h['max_nodes'],f'{path}: checkpoint/node-width mismatch')
        require(int(np.max(arrays['program_op']))<h['num_ops'],f'{path}: operator outside checkpoint vocabulary')
        tc=np.asarray(arrays['target_centers']);tm=np.asarray(arrays['target_mask'],bool)
        require(tc.shape==tm.shape and tm.ndim==2 and np.all(tm.any(axis=1)),f'{path}: invalid target mask')
        require(np.isfinite(tc[tm]).all() and np.isfinite(arrays['nearest_center']).all(),f'{path}: invalid labels')
        ff=model_input_fingerprints(arrays)
        within+=n-len(set(ff)); within+=len(fps & set(ff));fps.update(ff);rows+=n
        r=file_record(path);r.update(n=n,input_keys=sorted(REQUIRED));records.append(r)
        print(f'[TRAIN INPUT] {label} {i+1}/{len(paths)} rows={rows:,}',flush=True)
    return records,fps,{'n':rows,'unique_exact_model_inputs':len(fps),'duplicate_input_count':within,
                        'claim':'exact active prefix/affine equality only; not algebraic-equivalence certification'}


def run(a):
    root=a.out;root.mkdir(parents=True,exist_ok=True);(root/'audit').mkdir(exist_ok=True)
    if (root/'protocol.json').exists():
        p=load_protocol(root)
        for rec in p['train_shards']+p['val_shards']:check_record(rec)
        print('[UNCHANGED] Existing protocol reused. No seeds/hyperparameters were changed.')
        return p
    import torch
    stage2=a.stage2_root
    final_path=stage2/'evaluation/final_evaluation_manifest.json'
    fm=read_json(final_path)
    gp=stage2/'generated/fresh_generation_manifest.json'
    require(sha_file(gp)==fm['generation_manifest_sha256'],'Stage 2 generation manifest changed')
    gm=read_json(gp)
    pp=a.frozen_policy or Path(fm['frozen_policy'])
    require(sha_file(pp)==fm['frozen_policy_sha256'],'Frozen policy changed')
    policy=read_json(pp)
    require(policy.get('selected_budget')==10 and policy.get('global_requested_top_k')==1,'Expected frozen B=10 / top-1')
    require(policy.get('no_local_representation') is True and policy.get('no_local_neural_regressor') is True,'Wrong method family')
    cp=a.reference_checkpoint or Path(policy['resolved_global_checkpoint'])
    require(sha_file(cp)==policy['global_checkpoint_sha256'],'Reference checkpoint is not the Stage 2 frozen checkpoint')
    require(a.device=='cpu' or torch.cuda.is_available(),'CUDA unavailable. Activate H100 environment before inspect.')
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    require(ck.get('schema')=='global_interval_program_v1','Unexpected reference checkpoint schema')
    args=ck['args'];args=dict(args) if isinstance(args,dict) else vars(args)
    write_json(root/'audit/reference_checkpoint_args.json',args)
    missing=[k for k in HYPER_KEYS if k not in args]
    require(not missing, f'Checkpoint does not record {missing}; refuse to invent historical training parameters. Return inspect ZIP.')
    h={k:json_safe(args[k]) for k in HYPER_KEYS}
    require(h['model']=='transformer' and int(h['top_k'])==25,'Expected original trained Transformer with 25 queries')
    require(h['max_len']==h['max_nodes']+3,'Invalid original token sequence length')
    require(h['epochs']>=1 and h['num_workers']>=0 and h['batch_size']>=1,'Invalid train arguments')
    require(bool(args.get('data_dir')) or a.train_data_dir is not None, 'Checkpoint has no original data_dir; provide the original training corpus explicitly.')
    td=a.train_data_dir or Path(args.get('data_dir',''))
    td=Path(td).expanduser().absolute()
    require(td.is_dir(), f'Original checkpoint data_dir is missing: {td}. '
            'Set TRAIN_DATA_DIR to the actual original prefix-program train/val corpus, not a different dataset.')
    # Do NOT infer a training corpus from evaluation filename/size or from the paper.
    forbidden=[Path(d['directory']).resolve() for d in gm['draws']]
    require(all(td.resolve()!=x and x not in td.resolve().parents for x in forbidden), 'Fresh evaluation corpus cannot be training data')
    train=sorted(td.glob('train_shard*.npz'),key=shard_num)
    val=sorted(td.glob('val_shard*.npz'),key=shard_num)
    require(bool(train) and bool(val),'Require explicit original train_shard*/val_shard* names. No fallback split inference.')
    require(not(set(x.resolve() for x in train)&set(x.resolve() for x in val)),'Train/val paths overlap')
    trainer=a.project/'complex_training/train_global_interval_program.py'
    require(sha_file(trainer)==TRAINER_SHA==fm['interval_train_code_sha256'],
            'Training source differs from the inspected source. Return source audit before training.')
    sources={'trainer':file_record(trainer),
             'evaluator':file_record(a.project/'predict/evaluate_program_global_local_pipeline.py'),
             'benchmark':file_record(a.project/'predict/benchmark_classical_root_baselines.py'),
             'base':file_record(a.project/'predict/evaluate_global_local_pipeline.py'),
             'expr':file_record(a.project/'complex_training/expression_program.py'),
             'complex_runtime':file_record(a.project/'predict/complex_equation_runtime.py')}
    require(sources['evaluator']['sha256']==fm['evaluator_sha256'],'Evaluator source changed')
    require(sources['benchmark']['sha256']==fm['benchmark_sha256'],'Newton source changed')
    with zipfile.ZipFile(root/'audit/server_sources.zip','w',zipfile.ZIP_DEFLATED) as z:
        for k,r in sources.items(): z.write(r['path'],f'{k}/{Path(r["path"]).name}')
    stub={'sources':sources};m=original_trainer(stub)
    # The source originally derives num_ops/max_nodes from the FIRST train shard.
    mn,no=m.verify_keys(str(train[0]))
    require((mn,no)==(h['max_nodes'],h['num_ops']),
            f'First training shard implies {(mn,no)}, checkpoint expects {(h["max_nodes"],h["num_ops"])}')
    model=m.GlobalIntervalModel(h['model'],h['top_k'],h['num_ops'],h['max_len'],h['d_model'])
    model.load_state_dict(ck['model_state'],strict=True)
    del model
    train_recs,tf,train_stats=inspect_training_files(train,h,'train')
    val_recs,vf,val_stats=inspect_training_files(val,h,'val')
    overlap=len(tf&vf)
    write_json(root/'audit/training_data_audit.json',{'train':train_stats,'val':val_stats,
               'train_val_exact_model_input_overlap':overlap,
               'recorded_checkpoint_data_dir':args.get('data_dir'), 'actual_training_data_dir':str(td),
               'historical_training_bytes_proven':False})
    require(overlap==0, f'Train/validation share {overlap} exact model inputs. Not silently removed; inspect this corpus first.')
    os.environ.update(PROJECT_ROOT=str(a.project),BASE_EVALUATOR=sources['base']['path'],
                      EXPRESSION_RUNTIME=sources['expr']['path'],COMPLEX_RUNTIME=sources['complex_runtime']['path'])
    ev=import_path(Path(sources['evaluator']['path']),'stage4_inspect_runtime')
    draws=[];prior_fps=set()
    for d in gm['draws']:
        did=int(d['draw_id']);dd=stage2/'generated'/Path(d['directory']).name
        paths=[]
        for sh in (18,19):
            found=sorted(dd.glob(f'test_shard_{sh:02d}_*.npz'))
            require(len(found)==1,f'Fresh draw {did} shard {sh} ambiguous');paths.extend(found)
        data=ev.load_test_data([str(x) for x in paths],max_samples=0)
        n=len(data['equation_id']);require(n==int(d['test_rows']), 'Fresh test row count mismatch')
        ff=set(model_input_fingerprints(data))
        audit={'draw_id':did,'train_overlap':len(tf&ff),'val_overlap':len(vf&ff),
               'earlier_draw_overlap':len(prior_fps&ff),'n':n}
        write_json(root/f'audit/draw_{did}_input_overlap.json',audit)
        require(audit['train_overlap']==0 and audit['val_overlap']==0 and audit['earlier_draw_overlap']==0,
                f'Draw {did}: exact model-input overlap: {audit}. Check data provenance; do not silently drop rows.')
        prior_fps|=ff
        dm=read_json(dd/'manifest.json')
        draws.append({'draw_id':did,'generator_seed':int(d['seed']),'n':n,'shards':[file_record(x) for x in paths],
                      'schema':dm.get('schema'),'template_count':len(np.unique(data.get('template_id',[])))})
    require(sorted(d['draw_id'] for d in draws)==DRAWS,'Expected exactly the three existing draws')
    p={'schema':'global_training_multiseed_stage4_v1','created_unix':time.time(),
       'study_role':'fixed-protocol training-seed robustness on previously evaluated fresh draws; NOT a new untouched test',
       'train_seeds':SEEDS,'draws':DRAWS,'reference_in_seed_mean':False,'all_runs_initialized_from_scratch':True,
       'training_top_k':25,'inference_top_k':1,'policy':policy,
       'project':str(a.project),'stage2_root':str(stage2),'device':a.device,
       'reference_checkpoint':file_record(cp),'reference_model_state_sha256':state_hash(ck['model_state']),
       'training_data_dir':str(td),'original_checkpoint_data_dir':args.get('data_dir'),
       'training_data_override_explicit':a.train_data_dir is not None,
       'hyperparameters':h,'train_shards':train_recs,'val_shards':val_recs,
       'train_stats':train_stats,'val_stats':val_stats,'fresh_draws':draws,
       'sources':sources,'package_code':{k:file_record(PACKAGE_ROOT/k) for k in PACKAGE_CODE},
       'frozen_policy_record':file_record(pp),'stage2_manifest_record':file_record(final_path),
       'generation_manifest_record':file_record(gp),'environment':environment(),
       'checkpoint_selection':'top5_hit + 0.25*target_recall25 - 1e-4*mean_min_center_distance; improvement > 1e-7',
       'inference_batch_size':4096,'correction_chunk_size':250,
       'max_epochs':h['epochs'],'no_test_in_training_loop':True,'evaluation_requires_all_five_training_runs':True}
    p['protocol_sha256']=digest_json(p)
    write_json(root/'protocol.json',p)
    print('\n[FROZEN STAGE4 PROTOCOL]')
    print('Training dataset:',td,'train n=',train_stats['n'],'val n=',val_stats['n'])
    print('Hyperparameters:',h)
    print('Seeds:',SEEDS,'Training queries=25 / inference centers=1 / rescue B=10')
    print('No weights loaded into new training runs. Reference checkpoint is for configuration only.')
    return p


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,required=True);ap.add_argument('--stage2-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--train-data-dir',type=Path)
    ap.add_argument('--frozen-policy',type=Path);ap.add_argument('--reference-checkpoint',type=Path)
    ap.add_argument('--device',default='cuda')
    a=ap.parse_args()
    a.project=a.project.expanduser().absolute();a.stage2_root=a.stage2_root.expanduser().absolute();a.out=a.out.expanduser().absolute()
    with lock(a.out/'.inspect.lock'):
        try:
            p=run(a);write_json(a.out/'audit/inspect_status.json',{'status':'ok','protocol_sha256':p['protocol_sha256']})
        except BaseException as e:
            write_json(a.out/'audit/inspect_status.json',{'status':'failed','error':f'{type(e).__name__}: {e}'})
            raise

if __name__=='__main__':main()
