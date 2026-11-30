#!/usr/bin/env python3
"""Fresh-process and resident timing worker. No driver CUDA fork is used."""
import time
WORKER_START=time.perf_counter()
import argparse, contextlib, json, os, sys, traceback
from pathlib import Path


def parse():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['check','warm','cold'],required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--job',type=Path)
    return p.parse_args()


def setup(p,need_model):
    from common6 import runtime_environment
    from matched_core import import_path
    import torch
    t=time.perf_counter();torch.set_num_threads(p['torch_threads']);torch.set_num_interop_threads(1)
    # Do not pool latency measurements from changed libraries/interpreters.
    current=runtime_environment(torch)
    for k in ('python','executable','platform','numpy','scipy','torch','torch_cuda'):
        if current[k]!=p['environment'][k]:
            raise RuntimeError(f'Timing environment changed ({k}); use a separate OUT_ROOT')
    project=Path(p['project'])
    os.environ.update(PROJECT_ROOT=str(project),BASE_EVALUATOR=str(project/'predict/evaluate_global_local_pipeline.py'),
        EXPRESSION_RUNTIME=str(project/'complex_training/expression_program.py'),COMPLEX_RUNTIME=str(project/'predict/complex_equation_runtime.py'))
    ev=import_path(project/'predict/evaluate_program_global_local_pipeline.py','stage6_equation_evaluator')
    bm=import_path(project/'predict/benchmark_classical_root_baselines.py','stage6_original_newton')
    tr=import_path(p['trainer']['path'],'stage6_original_model') if need_model else None
    module_s=time.perf_counter()-t
    t=time.perf_counter()
    device=torch.device(p['device']) if need_model else torch.device('cpu')
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable. No silent CPU fallback.')
        torch.cuda.set_device(device);torch.cuda.init();torch.cuda.synchronize(device)
    setup_s=time.perf_counter()-t
    return ev,bm,tr,device,module_s,setup_s


def quality(out,ref,center_ref=None):
    import numpy as np
    from common6 import compare,RESULT_KEYS
    q={'n':len(out['success']),'success_count':int(out['success'].sum()),'failure_count':int((~out['success']).sum()),
       'success_rate':float(out['success'].mean()),'mean_attempts':float(out['attempts'].mean()),
       'residual_nonfinite':int((~np.isfinite(out['residual'])).sum()),'comparison_to_stored':compare(out,ref),
       'center_differences_from_stored':int((out['global_center']!=center_ref).sum()) if center_ref is not None and 'global_center' in out else None}
    return q


def original_centers(ev,tr,device,ck,raw,B,log):
    import numpy as np
    from runtime6 import encode_equations
    with open(log,'a',encoding='utf-8') as f,contextlib.redirect_stdout(f):
        c,_,_=ev.predict_intervals(encode_equations(ev,raw),ck,tr,device,1,B)
    return np.asarray(c)[:,0].astype(np.float64)


def check(a,p):
    import numpy as np
    from common6 import (validate_records,load_archive,require,exact,align_rows,ids_of,assert_equal,RESULT_KEYS,runtime_environment,sha_file,write_json,load_json,telemetry,cached_trial,compare,save_trial,write_csv,atomic_npz)
    from runtime6 import ResidentGlobal,encode_equations,service,solve_batch,seeds_for
    from matched_core import CountedRuntime,Meter,ladder,subset,valid_bounds
    root=a.protocol.parent;validate_records(p['bound_records']);raw=load_archive(p['raw_input']['path'])
    validate_records([p['raw_input'],p['encoded_reference'],*p['references'].values()])
    ref=load_archive(p['references']['global_b10']['path'])
    ev,bm,tr,device,_,_=setup(p,True)
    model=ResidentGlobal(ev,tr,p['checkpoint']['path'],device)
    generated=encode_equations(ev,raw);enc=load_archive(p['encoded_reference']['path'])
    for k in ['program_op','program_value','program_node_count']:require(exact(generated[k],enc[k]),f'Prefix encoding mismatch: {k}')
    # Canonical full cohort: avoid confusing a subset/batch numeric change with refactor correctness.
    c=model.predict(raw,p['canonical_batch_size']);require(exact(c,ref['global_center']),'Canonical centers differ from Stage2. Stop; see numeric accuracy notes.')
    original=original_centers(ev,tr,device,p['checkpoint']['path'],raw,p['canonical_batch_size'],root/'original_inference_check.log')
    require(exact(c,original),'Resident refactor differs from original inference')
    idx=np.asarray(p['warm_indices'][:64],np.int64);small=subset(raw,idx);lo,hi=valid_bounds(small,*p['policy']['domain'])
    report={'status':'ok','prefix_exact':True,'canonical_center_exact_n':len(c),'numeric_n':len(idx),'methods':{}}
    for method in p['methods']:
        centers=c[idx] if method=='global_b10' else None
        plain=solve_batch(ev,bm.safeguarded_newton,small,method,centers,p['policy'])
        rr=align_rows(load_archive(p['references'][method]['path']),ids_of(small),False)
        r=assert_equal(plain,rr,method+' old result')
        # Same seed schedule through the counted engine to check removed hooks did not change the answer.
        recs=[]
        for i in range(len(idx)):
            row=subset(small,np.asarray([i]));s=seeds_for(method,ev,row,lo[i],hi[i],None if centers is None else centers[i])
            with CountedRuntime(ev) as rt:
                met=Meter(row,lo[i],hi[i]);recs.append(ladder(rt,bm.safeguarded_newton,met,s,[len(s)],p['policy']['tol'],p['policy']['maxiter'])[len(s)])
        counted={k:np.asarray([z[k] for z in recs]) for k in RESULT_KEYS}
        assert_equal(plain,counted,method+' uninstrumented/counting equivalence')
        report['methods'][method]=r
    report['environment']=runtime_environment(__import__('torch'))
    report['protocol_sha256']=sha_file(a.protocol)
    write_json(root/'check_complete.json',report)
    print(f'[CHECK PASS] full canonical {len(c)} centers; {len(idx)} numerical rows/method; no counters in timing path',flush=True)


def warm(a,p):
    import numpy as np
    from common6 import (validate_records,load_archive,require,exact,align_rows,ids_of,assert_equal,RESULT_KEYS,runtime_environment,sha_file,write_json,load_json,telemetry,cached_trial,compare,save_trial,write_csv,atomic_npz)
    from runtime6 import ResidentGlobal,service
    from matched_core import subset
    root=a.protocol.parent
    validate_records(p['bound_records']);require(load_json(root/'check_complete.json')['protocol_sha256']==sha_file(a.protocol),'Run check first')
    validate_records([p['raw_input'],p['encoded_reference'],*p['references'].values()])
    raw_all=load_archive(p['raw_input']['path']);raw=subset(raw_all,np.asarray(p['warm_indices'],np.int64));n=len(raw['equation_id'])
    refs={m:align_rows(load_archive(r['path']),ids_of(raw),False) for m,r in p['references'].items()}
    ev,bm,tr,device,_,_=setup(p,True)
    t=time.perf_counter();model=ResidentGlobal(ev,tr,p['checkpoint']['path'],device);load_s=time.perf_counter()-t
    env=runtime_environment(__import__('torch'));session=f'{int(time.time())}_{os.getpid()}'
    write_json(root/'sessions'/f'warm_{session}.json',{'environment':env,'telemetry':telemetry(),'warm_context_model_load_s':load_s})
    # Order chosen independently of results, balanced repeat blocks.
    rng=np.random.default_rng(20260911);jobs=[]
    for rep in range(p['warm_repeats']):
        cells=[(B,m) for B in p['batch_sizes'] for m in p['methods']];rng.shuffle(cells)
        for B,m in cells:jobs.append({'protocol_sha256':sha_file(a.protocol),'repeat':rep,'batch_size':B,'method':m,'n':n})
    warmed=set();oracle_checked=set()
    for ji,j in enumerate(jobs,1):
        B,m=j['batch_size'],j['method'];folder=root/'warm'/f'{m}_B{B}_r{j["repeat"]:02d}'
        if cached_trial(folder,j) is not None:
            print('[REUSE]',folder.name,flush=True);continue
        # Warm each condition after process start; these requests are not timed.
        warmkey=(B,m)
        if warmkey not in warmed:
            wr=subset(raw,np.arange(min(B,n)))
            for _ in range(p['warmup_requests_per_condition']):service(ev,bm.safeguarded_newton,model,wr,m,p['policy'],B)
            model.sync();warmed.add(warmkey)
        print(f'[WARM START {ji}/{len(jobs)}] {m} B={B} r={j["repeat"]} n={n}',flush=True)
        tel_before=telemetry();pieces=[];request_records=[]
        for start in range(0,n,B):
            stop=min(start+B,n)
            # CPU methods do not synchronize unrelated GPU work.
            if m=='global_b10':model.sync()
            t0=time.perf_counter()
            req=subset(raw,np.arange(start,stop,dtype=np.int64))
            result=service(ev,bm.safeguarded_newton,model,req,m,p['policy'],B)
            if m=='global_b10':model.sync()
            elapsed=time.perf_counter()-t0
            # No counters, validation, hashes, disk or log IO above the stop stamp.
            request_records.append({'start':start,'n':stop-start,'seconds':elapsed,'full_size_request':stop-start==B})
            pieces.append(result)
        outputs={k:np.concatenate([z[k] for z in pieces]) for k in pieces[0]}
        q=quality(outputs,refs[m],refs['global_b10']['global_center'])
        if m!='global_b10':assert_equal(outputs,refs[m],m+' baseline changed')
        elif B not in oracle_checked:
            oracle=original_centers(ev,tr,device,p['checkpoint']['path'],raw,B,root/'original_inference_check.log')
            require(exact(outputs['global_center'],oracle),f'B={B}: resident does not match SAME-BATCH original inference')
            oracle_checked.add(B)
        # Bitwise center equality is not guaranteed ACROSS batch sizes. Record all
        # condition-specific outputs instead of forcing/reference-seed substitution.
        previous=root/'warm'/f'{m}_B{B}_r00'/'outputs.npz'
        repeat_equal=None
        if j['repeat']>0 and previous.exists():
            refrep=load_archive(previous);repeat_equal=compare(outputs,refrep)['all_equal']
        metrics={**j,'session':session,'timing_scope':p['warm_boundary'],'global_checkpoint_resident_in_process':True,'neural_model_used':m=='global_b10',
            'seconds_sum_requests':sum(z['seconds'] for z in request_records),'n_requests':len(request_records),
            'ms_per_equation':1000*sum(z['seconds'] for z in request_records)/n,'requests':request_records,
            'quality':q,'same_condition_repeat_exact':repeat_equal,'before':tel_before,'after':telemetry()}
        save_trial(folder,j,metrics,outputs)
        print(f'[WARM {ji}/{len(jobs)}] {m} B={B} r={j["repeat"]} {metrics["ms_per_equation"]:.6f} ms/eq success={q["success_count"]}/{n} center_diff={q["center_differences_from_stored"]}',flush=True)
    # Independent component profile. Extra sync points deliberately not in clean E2E runs.
    components=[]
    for B in p['batch_sizes']:
        rr=subset(raw,np.arange(min(B,n)))
        for _ in range(2):model.predict(rr,B)
        model.sync()
        for rep in range(p['component_repeats']):
            prof={};model.sync();t=time.perf_counter();service(ev,bm.safeguarded_newton,model,rr,'global_b10',p['policy'],B,prof);model.sync()
            components.append({'batch_size':B,'actual_n':len(rr['equation_id']),'repeat':rep,**prof,'diagnostic_total_seconds':time.perf_counter()-t,
                'scope':p['component_boundary'],'session':session})
    write_csv(root/'components.csv',components)
    write_json(root/'warm_complete.json',{'status':'ok','protocol_sha256':sha_file(a.protocol),'trial_count':len(jobs)})


def cold(a,p):
    # Import/setup/IO costs are retained below. NO validation/model warmup before first request.
    import numpy as np
    from common6 import (validate_records,load_archive,require,exact,align_rows,ids_of,assert_equal,RESULT_KEYS,runtime_environment,sha_file,write_json,load_json,telemetry,cached_trial,compare,save_trial,write_csv,atomic_npz)
    from runtime6 import ResidentGlobal,service
    j=load_json(a.job);root=a.protocol.parent
    t=time.perf_counter();raw=load_archive(j['input_path']);input_io_s=time.perf_counter()-t
    ev,bm,tr,device,modules_s,setup_s=setup(p,j['method']=='global_b10')
    before_model=time.perf_counter();model=ResidentGlobal(ev,tr,p['checkpoint']['path'],device) if j['method']=='global_b10' else None
    model_load_s=time.perf_counter()-before_model if model is not None else 0.0
    first_start=time.perf_counter()
    result=service(ev,bm.safeguarded_newton,model,raw,j['method'],p['policy'],j['inference_batch_size'])
    if model is not None:model.sync()
    finish=time.perf_counter()
    # Tell parent as soon as arrays are ready, BEFORE auditing or NPZ serialization.
    print('__STAGE6_READY__',flush=True)
    # Everything after this line is outside the process-to-ready time.
    ref=align_rows(load_archive(p['references'][j['method']]['path']),ids_of(raw),False)
    base=align_rows(load_archive(p['references']['global_b10']['path']),ids_of(raw),False)
    q=quality(result,ref,base['global_center'])
    if j['method']!='global_b10':assert_equal(result,ref,'cold baseline replay')
    else:
        oracle=original_centers(ev,tr,device,p['checkpoint']['path'],raw,j['inference_batch_size'],root/'cold_oracle.log')
        require(exact(result['global_center'],oracle),'Cold resident does not match same-batch original inference')
    metrics={**j,'session':f'{int(time.time())}_{os.getpid()}',
        'process_cold_not_storage_cold':True,'input_io_seconds':input_io_s,'project_module_import_seconds':modules_s,
        'runtime_cuda_setup_seconds':setup_s,'checkpoint_load_build_transfer_seconds':model_load_s,
        'first_service_seconds':finish-first_start,'worker_entry_to_ready_seconds':finish-WORKER_START,
        'worker_pre_service_seconds':first_start-WORKER_START,
        'startup_excluding_input_io_seconds':first_start-WORKER_START-input_io_s,
        'quality':q,'environment':runtime_environment(__import__('torch')),'telemetry_after':telemetry(),
        'scope':p['cold_boundary']}
    folder=Path(j['result_dir']);folder.mkdir(parents=True,exist_ok=True)
    atomic_npz(folder/'outputs.npz',**result);write_json(folder/'worker_metrics.json',metrics)


def main():
    a=parse();p=json.loads(a.protocol.read_text())
    {'check':check,'warm':warm,'cold':cold}[a.mode](a,p)

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();raise
