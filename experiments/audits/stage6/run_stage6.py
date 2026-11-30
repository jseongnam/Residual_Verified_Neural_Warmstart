#!/usr/bin/env python3
"""Inspect -> exact check -> warm -> process-cold -> summarize -> pack."""
from __future__ import annotations
import argparse, os, sys, subprocess, time, traceback, zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent


def parse():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['inspect','check','smoke','warm','cold','summarize','pack','all','full'])
    p.add_argument('--project',type=Path,default=Path('/root/project/dataset/math_agent_0731'))
    p.add_argument('--stage2-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/global_center_finalization/fresh_stage2'))
    p.add_argument('--stage3-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/fresh_r48_matched_stage3/draw0_full'))
    p.add_argument('--out-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/end_to_end_timing_stage6'))
    p.add_argument('--device',default='cuda:0');p.add_argument('--threads',type=int,default=1)
    p.add_argument('--expected-n',type=int,default=10000);p.add_argument('--smoke-n',type=int,default=64)
    p.add_argument('--fixture',action='store_true',help='Test-fixture mode, NOT research data')
    a=p.parse_args()
    for k in ['project','stage2_root','stage3_root','out_root']:setattr(a,k,getattr(a,k).expanduser().resolve())
    if a.threads<1:p.error('threads must be positive')
    a.mode='smoke' if a.action=='smoke' else 'full'
    return a


def worker(protocol,mode,log,job=None):
    from common6 import interpreter
    cmd=[interpreter(),'-u',str(HERE/'worker6.py'),'--mode',mode,'--protocol',str(protocol)]
    if job is not None:cmd+=['--job',str(job)]
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        t=time.perf_counter();proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        ready=None
        for line in proc.stdout:
            if line.strip()=='__STAGE6_READY__':
                ready=time.perf_counter()-t
            f.write(line);f.flush()
            if mode!='cold':print(line,end='',flush=True)
        rc=proc.wait()
    if rc:raise RuntimeError(f'{mode} worker failed rc={rc}; see {log}')
    if mode=='cold' and ready is None:raise RuntimeError(f'Cold worker produced no ready signal: {log}')
    return ready


def cold_runs(protocol):
    import numpy as np
    from common6 import load_json,sha_file,validate_records,require,cached_trial,write_json,save_trial,load_archive,telemetry
    p=load_json(protocol);root=protocol.parent
    require(load_json(root/'check_complete.json')['protocol_sha256']==sha_file(protocol),'Run check before cold')
    validate_records(p['bound_records']);rng=np.random.default_rng(713)
    jobs=[]
    for rep in range(p['cold_repeats']):
        cells=[(n,m) for n in p['cold_sizes'] for m in p['methods']];rng.shuffle(cells)
        for n,m in cells:
            folder=root/'cold'/f'{m}_N{n}_r{rep:02d}'
            jobs.append({'protocol_sha256':sha_file(protocol),'n':n,'method':m,'repeat':rep,'input_path':p['cold_inputs'][str(n)]['path'],
                'inference_batch_size':min(4096,n),'result_dir':str(folder)})
    for i,j in enumerate(jobs,1):
        folder=Path(j['result_dir'])
        if cached_trial(folder,j) is not None:print('[REUSE COLD]',folder.name,flush=True);continue
        jobfile=root/'jobs'/f'cold_{i:04d}.json';write_json(jobfile,j)
        # Telemetry/hash checks outside the launch->ready timer.
        validate_records([p['cold_inputs'][str(j['n'])]])
        before=telemetry();ready=worker(protocol,'cold',root/'logs'/f'cold_{i:04d}.log',jobfile)
        metrics=load_json(folder/'worker_metrics.json')
        metrics.update(parent_process_to_ready_seconds=ready,parent_process_to_ready_ms_per_equation=1000*ready/j['n'],telemetry_before=before)
        save_trial(folder,j,metrics,load_archive(folder/'outputs.npz'))
        print(f'[COLD {i}/{len(jobs)}] {j["method"]} N={j["n"]} r={j["repeat"]} process->ready={ready:.4f}s first service={metrics["first_service_seconds"]:.4f}s',flush=True)
    write_json(root/'cold_complete.json',{'status':'ok','protocol_sha256':sha_file(protocol),'trial_count':len(jobs)})


def pack(root):
    from common6 import load_json,write_json
    flags={k:(root/(k+'_complete.json')).is_file() for k in ['inspect','check','warm','cold','reports']}
    write_json(root/'run_status.json',{'status':'ok' if all(flags.values()) else 'partial','completed':flags,'mode':root.name})
    dest=root.parent/f'results_to_share_stage6_{root.name}.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob('*')):
            if f.is_file() and f.suffix in ('.json','.csv','.md','.txt','.log','.png','.svg') and '.lock' not in f.name:
                z.write(f,str(Path(root.name)/f.relative_to(root)))
        for f in sorted(HERE.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts and f.suffix in ('.py','.sh','.md','.txt','.json'):
                z.write(f,str(Path('stage6_source')/f.relative_to(HERE)))
    print('[SHARE]',dest,flush=True)


def main():
    a=parse()
    # Set before numerical imports. No system driver/environment changes.
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]=str(a.threads)
    from common6 import lock,load_json,require,write_json,sha_file
    root=a.out_root/a.mode;root.mkdir(parents=True,exist_ok=True)
    with lock(a.out_root/'.stage6.lock'):
        protocol=root/'protocol.json'
        if a.action in ['inspect','smoke','all','full']:
            import torch
            torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
            from prepare6 import prepare
            protocol=prepare(a)
        else:
            require(protocol.is_file(),'Run inspect first')
            pp=load_json(protocol)
            require(pp['device']==a.device and pp['torch_threads']==a.threads,'Device/thread protocol changed; use separate OUT_ROOT')
            require(pp['project']==str(a.project) and pp['stage2_root']==str(a.stage2_root) and pp['stage3_root']==str(a.stage3_root),'Bound source paths changed')
            require(pp['thread_settings']=={k:os.environ.get(k) for k in pp['thread_settings']},'Thread environment changed')
            require(pp['code_hashes']=={q.name:sha_file(q) for q in sorted(HERE.glob('*.py'))},'Stage6 code changed since inspect; use separate output')
        actions=['check','warm','cold','summarize','pack'] if a.action in ['all','full','smoke'] else [a.action]
        for action in actions:
            if action=='inspect':continue
            if action=='check':worker(protocol,'check',root/'logs'/'check.log')
            elif action=='warm':worker(protocol,'warm',root/'logs'/'warm.log')
            elif action=='cold':cold_runs(protocol)
            elif action=='summarize':
                from report6 import summarize
                summarize(root)
            elif action=='pack':pack(root)

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.exit(1)
