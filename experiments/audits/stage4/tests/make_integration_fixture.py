"""Tiny synthetic server layout for CPU CLI integration tests. NOT research data."""
from pathlib import Path
from types import SimpleNamespace
import os, shutil, sys, json, hashlib
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parents[1]))
from stage4_common import *
from matched_core import import_path, numerical_spec, subset, Meter, CountedRuntime, offsets10, ladder
from test_stage4 import tiny_arrays


def make(root):
    torch.set_num_threads(1)
    project=root/'project';(project/'predict').mkdir(parents=True);(project/'complex_training').mkdir()
    src=Path(__file__).parent/'reference_sources'
    names={
       '00_evaluate_program_global_local_pipeline.py':'predict/evaluate_program_global_local_pipeline.py',
       '01_benchmark_classical_root_baselines.py':'predict/benchmark_classical_root_baselines.py',
       '02_evaluate_global_local_pipeline.py':'predict/evaluate_global_local_pipeline.py',
       '03_complex_equation_runtime.py':'predict/complex_equation_runtime.py',
       '04_expression_program.py':'complex_training/expression_program.py',
       'train_global_interval_program.py':'complex_training/train_global_interval_program.py'}
    for s,d in names.items():shutil.copy2(src/s,project/d)
    td=project/'original_training';td.mkdir()
    for split,sh,shift in [('train',0,0),('val',16,1),('test',18,2)]:
        np.savez(td/f'{split}_shard_{sh:02d}.npz',**tiny_arrays(8,shift,96))
    trpath=project/'complex_training/train_global_interval_program.py'
    sys.path.insert(0,str(trpath.parent));import train_global_interval_program as tr
    h=dict(model='transformer',top_k=25,center_scale=8.,max_decode_center=64.,d_model=16,
           batch_size=4,num_workers=0,epochs=1,patience=30,lr=.0003,weight_decay=.0001,
           grad_clip=1.,no_amp=True,max_nodes=96,num_ops=22,max_len=99,seed=1234,
           data_dir=str(td),out_dir=str(project/'original_models'),checkpoint=None,run_test=False,test_only=False)
    tr.seed_everything(6000);model=tr.GlobalIntervalModel('transformer',25,22,99,16)
    ckpt=project/'reference.pt';torch.save({'schema':'global_interval_program_v1','args':h,'model_state':model.state_dict(),'epoch':1,'metrics':{}},ckpt)
    stage2=root/'stage2';gen=stage2/'generated';ed=stage2/'evaluation';gen.mkdir(parents=True);ed.mkdir()
    pp=root/'frozen_policy.json'
    policy=read_json(Path(__file__).parents[1]/'evidence/frozen_policy_reference.json')
    policy.update(global_checkpoint_root=str(ckpt),resolved_global_checkpoint=str(ckpt),global_checkpoint_sha256=sha_file(ckpt))
    write_json(pp,policy)
    os.environ.update(PROJECT_ROOT=str(project),BASE_EVALUATOR=str(project/'predict/evaluate_global_local_pipeline.py'),
       EXPRESSION_RUNTIME=str(project/'complex_training/expression_program.py'),COMPLEX_RUNTIME=str(project/'predict/complex_equation_runtime.py'))
    ev=import_path(project/'predict/evaluate_program_global_local_pipeline.py','fixture_evaluator')
    bm=import_path(project/'predict/benchmark_classical_root_baselines.py','fixture_benchmark')
    draw_meta=[]
    for did in DRAWS:
        dd=gen/f'fresh_draw_{did}';dd.mkdir()
        for sh in (18,19):
            roots=np.asarray([10+did*5+(sh-18)+i/8 for i in range(4)],np.float64)
            n=len(roots);rt=np.full((n,16),np.nan);rt[:,0]=roots
            ty=np.full((n,6),255,np.uint8);ty[:,0]=0
            coef=np.zeros((n,6),np.float32);coef[:,0]=1
            p1=coef.copy();tc=np.zeros((n,16),np.int64);tc[:,0]=np.floor(roots+.5).astype(int)
            mask=np.zeros((n,16),bool);mask[:,0]=True
            np.savez(dd/f'test_shard_{sh:02d}_000004.npz',bias=-roots,n_terms=np.ones(n,np.uint8),
                atom_type=ty,atom_coef=coef,atom_p1=p1,atom_p2=np.zeros((n,6),np.float32),
                affine_a=np.ones(n,np.float32),affine_b=np.zeros(n,np.float32),
                roots_all=rt,root_count=np.ones(n,np.uint8),root_nearest=roots,target_centers=tc,target_mask=mask,
                valid_x_lo=np.full(n,-48.,np.float64),valid_x_hi=np.full(n,48.,np.float64),
                template_id=np.zeros(n,np.int16),equation_id=np.arange(n,dtype=np.int64)+(sh-18)*n)
        write_json(dd/'manifest.json',{'schema':'realworld_global_interval_v1','templates':[{'id':0,'key':'synthetic_fixture'}]})
        data=ev.load_test_data([str(x) for x in sorted(dd.glob('test*.npz'))],max_samples=0)
        spec=numerical_spec(data)
        centers,_,_=ev.predict_intervals(spec,str(ckpt),tr,torch.device('cpu'),1,4)
        recs=[]
        with CountedRuntime(ev) as rt:
            for i in range(8):
                rs=subset(spec,np.asarray([i]));met=Meter(rs,-48,48)
                recs.append(ladder(rt,bm.safeguarded_newton,met,offsets10(float(centers[i,0]),0.),[10],1e-10,20)[10])
        ar={k:np.asarray([r[k] for r in recs]) for k in recs[0]}
        ar.update(equation_id=data['equation_id'],global_center=centers[:,0].astype(float),
                  nf_proposal_accounted=np.zeros(8,int),selected_budget=np.full(8,10,int))
        ar['nf_total_accounted']=ar['nf_correction']+ar['nf_verification']+ar['nf_search']
        np.savez_compressed(ed/f'fresh_draw_{did}_predictions.npz',**ar)
        row={'draw_id':did,'generator_seed':100+did,'n':8,'success_count':int(ar['success'].sum()),'success_rate':float(ar['success'].mean()),
             'nf_total_mean':float(ar['nf_total_accounted'].mean()),'nf_correction_mean':float(ar['nf_correction'].mean()),
             'nf_verification_mean':float(ar['nf_verification'].mean()),'nd_requested_mean':float(ar['nd_requested'].mean()),'attempts_mean':float(ar['attempts'].mean())}
        write_json(ed/f'fresh_draw_{did}_summary.json',row)
        dig=hashlib.sha256('\n'.join(str(x) for x in data['equation_id']).encode()).hexdigest()
        draw_meta.append({'draw_id':did,'seed':100+did,'directory':str(dd),'test_rows':8,
                        'test_equation_ids_sha256':dig,'manifest_schema':'realworld_global_interval_v1'})
    gp=gen/'fresh_generation_manifest.json'
    write_json(gp,{'historical_generator_verified_by_exact_reproduction':True,
                 'all_draws_generated_before_any_evaluation':True,'draws':draw_meta,
                 'NOTE':'SYNTHETIC TEST FIXTURE. No historical research corpus was used.'})
    write_json(ed/'final_evaluation_manifest.json',{'frozen_policy':str(pp),'frozen_policy_sha256':sha_file(pp),
          'generation_manifest':str(gp),'generation_manifest_sha256':sha_file(gp),
          'evaluator_sha256':sha_file(project/'predict/evaluate_program_global_local_pipeline.py'),
          'benchmark_sha256':sha_file(project/'predict/benchmark_classical_root_baselines.py'),
          'interval_train_code_sha256':sha_file(trpath)})
    return project,stage2

if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True);print(make(root))
