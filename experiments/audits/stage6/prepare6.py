"""Read-only binding to Stage2/3 artifacts. No timing or model selection here."""
from __future__ import annotations
import hashlib, os, sys, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from common6 import *
from matched_core import numerical_spec, valid_bounds
from stage3_inputs import prepare as prepare_stage3
from runtime6 import raw_equations


def prepare(a):
    out=a.out_root/a.mode;out.mkdir(parents=True,exist_ok=True)
    ctx=prepare_stage3(SimpleNamespace(stage2_root=a.stage2_root,frozen_policy=None,project=a.project,
        evaluator=None,benchmark=None,draw=0,out=out/'binding',mode='full',expected_n=a.expected_n,smoke_samples=64))
    require(ctx['budget']==10 and ctx['tol']==1e-10 and ctx['maxiter']==20,'Expected unchanged B10/tau1e-10/maxiter20 policy')
    fm=load_json(a.stage2_root/'evaluation/final_evaluation_manifest.json')
    policy=ctx['policy'];ckpt=Path(policy['resolved_global_checkpoint']).expanduser().resolve()
    matching_hash(ckpt,policy['global_checkpoint_sha256'],'frozen global checkpoint')
    trainer=a.project/'complex_training/train_global_interval_program.py'
    matching_hash(trainer,fm['interval_train_code_sha256'],'global trainer/model definition')
    raw=raw_equations(ctx['spec']);ids=ids_of(raw);n=len(ids)
    # Label-free input bundle; dtype normalization/NPZ IO is OFFLINE and explicit.
    inputs=out/'inputs';inputs.mkdir(exist_ok=True)
    for name,data in [('equations.npz',raw),('encoded_reference.npz',ctx['spec']),('stage2_reference.npz',ctx['reference'])]:
        path=inputs/name
        if path.exists():
            old=load_archive(path);require(set(old)==set(data) and all(exact(old[k],data[k]) for k in old),'Input bundle content changed')
        else:atomic_npz(path,**data)
    refs={'global_b10':record(inputs/'stage2_reference.npz')}
    labels={'midpoint_b1':'midpoint_b1','midpoint_b10':'midpoint_b10','uniform_s10':'uniform_starts_s10_b10','grid_ranked_g129_b10':'grid_ranked_g129_b10'}
    s3p=load_json(a.stage3_root/'protocol.json');require(s3p.get('mode')=='full','Stage3 full protocol required')
    require(s3p.get('draw_id')==0,'Stage3 must be draw0')
    # Compare shard bytes, not just local equation IDs.
    expected_shards=[r['sha256'] for r in ctx['manifest']['shards']]
    require([r['sha256'] for r in s3p['input']['shards']]==expected_shards,'Stage3 data differs from Stage2')
    groupmap={'midpoint_b1':'midpoint','midpoint_b10':'midpoint','uniform_s10':'uniform_starts_s10','grid_ranked_g129_b10':'grid_ranked_g129'}
    for method,label in labels.items():
        path=a.stage3_root/'predictions'/f'{label}.npz'
        receipt=load_json(a.stage3_root/'groups'/f'{groupmap[method]}.json')
        matching_hash(path,receipt['hashes']['predictions/'+path.name],method)
        require(receipt['protocol_fingerprint']==s3p['fingerprint'],'Stage3 receipt protocol differs')
        ar=align_rows(load_archive(path),ids)
        p=inputs/f'{method}_reference.npz'
        if p.exists():require(all(exact(load_archive(p)[k],v) for k,v in ar.items()),'Reference data changed')
        else:atomic_npz(p,**ar)
        refs[method]=record(p)
    # Results-independent smoke/cold subsets; preserve full corpus order for warm runs.
    ranked=sorted(range(n),key=lambda i:hashlib.sha256(f'stage6-subset:{ids[i]}'.encode()).digest())
    warm_idx=np.arange(n) if a.mode=='full' else np.sort(np.asarray(ranked[:min(a.smoke_n,n)]))
    batch_sizes=[1,16,64,256,1024,4096] if a.mode=='full' else [1,16,64]
    if a.fixture:batch_sizes=[1,4,8]
    reps=5 if a.mode=='full' else 2
    cold_sizes=[1,256,n] if a.mode=='full' else [1,min(16,n)]
    if a.fixture:cold_sizes=[1,min(8,n)]
    cold_sizes=sorted(set(min(v,n) for v in cold_sizes))
    cold_inputs={}
    for size in cold_sizes:
        ix=np.sort(np.asarray(ranked[:size],np.int64));p=inputs/f'cold_request_n{size}.npz'
        payload=subset(raw,ix)
        if not p.exists():atomic_npz(p,**payload)
        else:require(all(exact(load_archive(p)[k],v) for k,v in payload.items()),'Cold request changed')
        cold_inputs[str(size)]=record(p)
    sources=list(ctx['manifest']['source_files'])+[record(trainer)]
    # Require same dependencies as Stage3, including base runtime, not only wrapper.
    srcmap={Path(r['path']).name:r['sha256'] for r in s3p['input']['source_files']}
    for r in sources:
        name=Path(r['path']).name
        if name in srcmap:require(srcmap[name]==r['sha256'],'Source changed after Stage3: '+name)
    recs=sources+[record(ckpt),record(Path(ctx['manifest']['frozen_policy'])),record(a.stage3_root/'protocol.json')]
    import torch
    env=runtime_environment(torch)
    env.pop('cuda_available',None) # availability query is not performance evidence
    p={'schema':'end_to_end_timing_stage6_v1','mode':a.mode,'fixture':bool(a.fixture),'project':str(a.project),
       'stage2_root':str(a.stage2_root),'stage3_root':str(a.stage3_root),'policy':policy,
       'checkpoint':record(ckpt),'trainer':record(trainer),'sources':sources,'bound_records':recs,
       'raw_input':record(inputs/'equations.npz'),'encoded_reference':record(inputs/'encoded_reference.npz'),
       'references':refs,'cold_inputs':cold_inputs,'n_full':n,'warm_indices':warm_idx.tolist(),
       'methods':METHODS,'batch_sizes':batch_sizes,'warm_repeats':reps,'warmup_requests_per_condition':2,
       'cold_repeats':5 if a.mode=='full' else 1,'cold_sizes':cold_sizes,'canonical_batch_size':4096,
       'component_repeats':5 if a.mode=='full' else 2,'device':a.device,'torch_threads':a.threads,
       'stage2_reference_summary':ctx['full_summary'],'environment':env,
       'code_hashes':{q.name:sha_file(q) for q in sorted(Path(__file__).parent.glob('*.py'))},
       'selection':'No model/budget/tolerance selection. Batch sizes are deployment conditions, all reported.',
       'input_boundary':'Dtype-normalized label-free equation parameter arrays in CPU memory. Include symbolic prefix encoding, numeric tokenization, H2D, forward, decoding, CPU Newton/rescue/final gate. Raw disk parsing/network queue/output serialization excluded from warm service.',
       'cold_boundary':'Fresh Python subprocess: interpreter+imports+prepared request NPZ IO+runtime setup+checkpoint loading+first complete request to ready signal. Disk cache NOT flushed. Process-cold, NOT machine/storage-cold.',
       'warm_boundary':'No model loading. Per request caller slicing, symbolic encoding through final host results; CUDA synchronized before start and before stop for neural requests. No equation counter hooks.',
       'component_boundary':'Separate sync-instrumented diagnostic pass; component sums are not substituted for clean end-to-end timing.',
       'batch_drift':'Canonical B4096 centers must match Stage2. Other batch sizes may change rounded centers; same-batch original-inference crosscheck required, report new successes/failures and center differences; never reuse stored centers in timed neural path.',
       'resumed_results':'Retain trial/session timestamps. Timings on resumed sessions are not a single uninterrupted block.',
       'baseline_implementation':'Same scalar CPU Newton and sequential seed logic. Grid sampling is vectorized per equation, not all-equation GPU/compiled solver. No claim to fastest optimized classical implementation.',
       'thread_settings':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']}}
    path=out/'protocol.json'
    if path.exists():require(load_json(path)==p,'Stage6 protocol changed. Use separate OUT_ROOT; do not mix timings.')
    else:write_json(path,p)
    write_json(out/'inspect_complete.json',{'status':'ok','protocol_sha256':sha_file(path),'n_full':n,'n_warm':len(warm_idx)})
    print(f'[INSPECT PASS] {out} n={n}, warm={len(warm_idx)} B={batch_sizes}; no training/data generation',flush=True)
    return path
