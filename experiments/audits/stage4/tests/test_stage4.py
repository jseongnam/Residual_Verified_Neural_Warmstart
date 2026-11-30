import sys, os, json, tempfile, copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).parents[1]))
from stage4_common import *
from train_stage4 import fit
from report_stage4 import aggregate
from evaluate_stage4 import residual_stats, summarize_one, bind_cohort
from matched_core import wilson

torch.set_num_threads(1)
SOURCE=Path(__file__).parent/'reference_sources/train_global_interval_program.py'


def tiny_arrays(n=8,shift=0, width=4):
    ops=np.tile(np.array([3,2,1,21],np.uint8),(n,1))
    if width>4:ops=np.pad(ops,((0,0),(0,width-4)))
    values=np.zeros((n,width),np.float32);values[:,2]=-np.linspace(.1+shift,.7+shift,n)
    return dict(program_op=ops,program_value=values,program_node_count=np.full(n,3,np.uint8),
         affine_a=np.ones(n,np.float32),affine_b=np.zeros(n,np.float32),
         target_centers=np.round(-values[:,2,None]).astype(np.int64),
         target_mask=np.ones((n,1),bool),nearest_center=np.round(-values[:,2]).astype(np.int64))


def tiny_protocol(tmp_path,epochs=2):
    t=tmp_path/'data';t.mkdir(exist_ok=True)
    train=t/'train_shard_00.npz';val=t/'val_shard_16.npz';test=t/'test_shard_18.npz'
    np.savez(train,**tiny_arrays());np.savez(val,**tiny_arrays(8,1));np.savez(test,**tiny_arrays(8,2))
    h=dict(model='transformer',top_k=25,center_scale=8.,max_decode_center=64.,d_model=16,
           batch_size=4,num_workers=0,epochs=epochs,patience=30,lr=.0003,weight_decay=.0001,
           grad_clip=1.,no_amp=True,max_nodes=4,num_ops=22,max_len=7)
    return dict(hyperparameters=h,sources={'trainer':file_record(SOURCE)},training_data_dir=str(t),
             train_shards=[file_record(train)],val_shards=[file_record(val)],
             reference_model_state_sha256='reference',protocol_sha256='fixture',device='cpu')


def test_source_exact_hash():assert sha_file(SOURCE)==TRAINER_SHA

def test_model_inputs_ignore_ids_and_labels():
    a=tiny_arrays();b=copy.deepcopy(a);b['equation_id']=np.arange(8)+90;b['root_nearest']=np.ones(8)*40
    assert model_input_fingerprints(a)==model_input_fingerprints(b)

def test_model_inputs_detect_value_change():
    a=tiny_arrays();b=copy.deepcopy(a);b['program_value'][0,2]+=1
    assert model_input_fingerprints(a)[0]!=model_input_fingerprints(b)[0]

def test_model_inputs_ignore_inactive_padding():
    a=tiny_arrays();b=copy.deepcopy(a);b['program_value'][:,3]=200
    assert model_input_fingerprints(a)==model_input_fingerprints(b)

def test_model_inputs_affine_change():
    a=tiny_arrays();b=copy.deepcopy(a);b['affine_a'][0]=2
    assert model_input_fingerprints(a)[0]!=model_input_fingerprints(b)[0]

def test_model_inputs_signed_zero():
    a=tiny_arrays();b=copy.deepcopy(a);b['affine_b'][:]=-0.
    assert model_input_fingerprints(a)==model_input_fingerprints(b)

def test_model_inputs_nonfinite_rejected():
    a=tiny_arrays();a['program_value'][0,1]=np.nan
    with pytest.raises(IntegrityError):model_input_fingerprints(a)

def test_args_no_reference_init(tmp_path):
    a=args_for_seed(tiny_protocol(tmp_path),2026,tmp_path/'fit')
    assert a.checkpoint is None and not a.run_test and not a.test_only and a.seed==2026
    assert a.top_k==25

def test_validation_score_source_rule():
    assert validation_score(dict(top5_hit=.8,target_recall25=.4,mean_min_center_distance=2))==.8+.25*.4-1e-4*2

def test_rng_restore():
    import random
    random.seed(11);np.random.seed(11);torch.manual_seed(11);r=capture_rng()
    expected=(random.random(),np.random.rand(),torch.rand(3))
    restore_rng(r);actual=(random.random(),np.random.rand(),torch.rand(3))
    assert expected[:2]==actual[:2] and torch.equal(expected[2],actual[2])

def test_initial_states_independent(tmp_path):
    p=tiny_protocol(tmp_path);m=original_trainer(p);hs=[]
    for s in SEEDS:
        m.seed_everything(s);hs.append(state_hash(m.GlobalIntervalModel('transformer',25,22,7,16).state_dict()))
    assert len(set(hs))==5

def test_resume_matches_continuous(tmp_path):
    p=tiny_protocol(tmp_path)
    fit(p,1234,tmp_path/'continuous')
    fit(p,1234,tmp_path/'resumed',stop_after_epoch=1)
    assert not(tmp_path/'resumed/training_complete.json').exists()
    fit(p,1234,tmp_path/'resumed')
    a=torch.load(tmp_path/'continuous/last.pt',weights_only=False,map_location='cpu')
    b=torch.load(tmp_path/'resumed/last.pt',weights_only=False,map_location='cpu')
    assert state_hash(a['model_state'])==state_hash(b['model_state'])
    assert a['best_score']==b['best_score'] and a['stale']==b['stale']
    assert a['scheduler_state']==b['scheduler_state']
    assert all(x['val_score']==y['val_score'] for x,y in zip(a['history'],b['history']))

def test_same_as_unmodified_training_loop(tmp_path,monkeypatch):
    p=tiny_protocol(tmp_path);m=original_trainer(p)
    a=args_for_seed(p,1234,tmp_path/'original')
    monkeypatch.setattr(m,'parse_args',lambda:a)
    m.main()
    fit(p,1234,tmp_path/'wrapper')
    original=torch.load(tmp_path/'original/global_interval_program_transformer_k25_seed1234/best.pt',weights_only=False,map_location='cpu')
    new=torch.load(tmp_path/'wrapper/best.pt',weights_only=False,map_location='cpu')
    assert state_hash(original['model_state'])==state_hash(new['model_state'])
    assert original['epoch']==new['epoch'] and original['metrics']==new['metrics']

def test_smoke_excluded_from_full(tmp_path):
    p=tiny_protocol(tmp_path);fit(p,1234,tmp_path/'smoke',smoke=True)
    assert read_json(tmp_path/'smoke/training_complete.json')['smoke']

def test_resume_wrong_seed_rejected(tmp_path):
    p=tiny_protocol(tmp_path);fit(p,1234,tmp_path/'fit',stop_after_epoch=1)
    with pytest.raises(IntegrityError):fit(p,2026,tmp_path/'fit')

def test_completed_checkpoint_tamper_rejected(tmp_path):
    p=tiny_protocol(tmp_path);fit(p,1234,tmp_path/'fit')
    (tmp_path/'fit/best.pt').write_bytes(b'bad')
    with pytest.raises(IntegrityError):fit(p,1234,tmp_path/'fit')

def test_hash_bf16_scalar():
    assert len(state_hash({'s':torch.tensor(1,dtype=torch.bfloat16)}))==64

def test_atomic_npz(tmp_path):
    p=tmp_path/'arr.npz';atomic_npz(p,ids=np.arange(4));assert np.array_equal(read_npz(p)['ids'],np.arange(4))

def test_nonfinite_residuals_not_hidden():
    r=residual_stats(np.array([1e-12,np.inf,np.nan]))
    assert r['residual_nonfinite_count']==2 and np.isinf(r['residual_max_all'])
    assert np.isinf(r['residual_p99_all'])

def synthetic_rows():
    return [dict(training_seed=s,draw_id=d,n=10000,success_rate=.999+d*.00001+i*.000001,
        nf_total_accounted_mean=9.+i,nd_requested_mean=4.+i/10,attempts_mean=1.2,
        residual_p99_finite=1e-11,failure_count=1) for d in DRAWS for i,s in enumerate(SEEDS)]

def test_seed_crossed_draw_aggregation():
    a,b,c=aggregate(synthetic_rows());assert len(a)==3 and len(b)==5 and c['n_independent_training_runs']==5
    assert c['nf_total_accounted_mean_mean']==11.
    assert np.isclose(c['nf_total_accounted_mean_sd_across_seed_means'],np.std([9,10,11,12,13],ddof=1))

def test_partial_seed_matrix_rejected():
    with pytest.raises(IntegrityError):aggregate(synthetic_rows()[:-1])

def test_five_seeds_not_six():
    assert len(SEEDS)==5 and 1234 in SEEDS

def test_wilson_reference():
    lo,hi=wilson(9998,10000);assert np.isclose(lo,.999271,rtol=0,atol=1e-6) and hi<1

def test_no_fresh_paths_in_training_source():
    import inspect,train_stage4
    s=inspect.getsource(train_stage4.fit)
    assert "'fresh_draws'" not in s and 'run_test=True' not in s

def test_forkserver_worker_importable():
    import subprocess
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    c=subprocess.run([sys.executable,str(Path(__file__).parent/'worker_probe.py')],env=env,
                     capture_output=True,text=True,timeout=45)
    assert c.returncode==0,c.stdout+'\n'+c.stderr
    assert 'FORKSERVER_DATASET_PASS' in c.stdout

def test_summary_costs_and_failures():
    ar=dict(success=np.array([True,False]),residual=np.array([1e-12,np.inf]),
        nf_total_accounted=np.array([3,10]),nf_correction=np.array([2,9]),nf_verification=np.array([1,1]),
        nf_inside_derivative=np.array([0,2]),nd_requested=np.array([1,3]),attempts=np.array([1,10]),
        iterations_solver_reported=np.array([1,20]))
    r=summarize_one(ar,1234,0,5)
    assert r['failure_count']==1 and r['nf_total_accounted_mean']==6.5 and r['residual_nonfinite_count']==1

def test_numerical_spec_excludes_root_labels():
    from matched_core import numerical_spec
    s=numerical_spec(dict(equation_id=np.arange(2),bias=np.zeros(2),root_nearest=np.ones(2),roots_all=np.ones((2,1)),target_centers=np.ones((2,1))))
    assert 'root_nearest' not in s and 'target_centers' not in s and 'roots_all' not in s

def test_json_hash_key_order():assert digest_json({'x':1,'y':2})==digest_json({'y':2,'x':1})

def test_record_changed_input(tmp_path):
    x=tmp_path/'x';x.write_text('one');r=file_record(x);x.write_text('two')
    with pytest.raises(IntegrityError):check_record(r)

def test_seed_standard_deviation_not_standard_error():
    rows=synthetic_rows();bd,bs,o=aggregate(rows)
    assert np.isclose(bd[0]['nf_total_accounted_mean_sd_across_seeds'],np.sqrt(2.5))
    assert not np.isclose(bd[0]['nf_total_accounted_mean_sd_across_seeds'],np.sqrt(2.5)/np.sqrt(5))
