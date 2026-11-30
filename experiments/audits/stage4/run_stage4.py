#!/usr/bin/env python3
"""Shell-facing orchestrator. Python executable symlinks are NEVER resolved."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from stage4_common import SEEDS, read_json,require,load_protocol,write_json

HERE=Path(__file__).parent


def invoke(script,args,log,seed=None):
    env=os.environ.copy()
    if seed is not None:env['PYTHONHASHSEED']=str(seed)
    # sys.executable is the invoked venv path. Do not Path.resolve() it.
    cmd=[sys.executable,'-u',str(HERE/script),*map(str,args)]
    print('[RUN]', ' '.join(cmd),flush=True);log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
        try:
            for line in p.stdout:
                print(line,end='',flush=True);f.write(line);f.flush()
            rc=p.wait()
        except BaseException:
            p.terminate();p.wait();raise
    if rc:raise RuntimeError(f'Command exited with {rc}; see {log}')


def pack(root):
    root.mkdir(parents=True,exist_ok=True)
    dest=root/'results_to_share_stage4.zip';tmp=root/'results_to_share_stage4.tmp.zip'
    # No datasets, torch checkpoints or RNG states in the share archive.
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==dest or p==tmp:continue
            rel=p.relative_to(root)
            if p.suffix not in ('.json','.csv','.md','.log','.txt') and p.name!='server_sources.zip':continue
            if p.stat().st_size>25*1024**2:continue
            z.write(p,str(rel))
    os.replace(tmp,dest);print('[SHARE]',dest,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['inspect','smoke','train','evaluate','summarize','pack','all'])
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--stage2-root',type=Path,required=True);ap.add_argument('--device',default='cuda')
    a=ap.parse_args();root=a.root.expanduser().absolute()
    try:
        if a.mode in ('inspect','all'):
            cmd=['--project',a.project,'--stage2-root',a.stage2_root,'--out',root,'--device',a.device]
            if os.environ.get('TRAIN_DATA_DIR'):cmd+=['--train-data-dir',os.environ['TRAIN_DATA_DIR']]
            invoke('prepare_stage4.py',cmd,root/'logs/inspect.log')
        if a.mode in ('smoke','all'):
            load_protocol(root)
            invoke('train_stage4.py',['--root',root,'--seed',SEEDS[0],'--smoke'],root/'logs/smoke_train.log',SEEDS[0])
        if a.mode in ('train','all'):
            load_protocol(root)
            require((root/'smoke_training'/f'seed_{SEEDS[0]}'/'training_complete.json').exists(),'Run smoke successfully before full training')
            for seed in SEEDS:
                invoke('train_stage4.py',['--root',root,'--seed',seed],root/f'logs/train_seed_{seed}.log',seed)
        if a.mode in ('evaluate','all'):
            invoke('evaluate_stage4.py',['--root',root],root/'logs/evaluate.log')
        if a.mode in ('summarize','all'):
            invoke('report_stage4.py',['--root',root],root/'logs/report.log')
    except BaseException as e:
        write_json(root/'last_command_error.json',{'mode':a.mode,'error':f'{type(e).__name__}: {e}'})
        pack(root);raise
    pack(root)

if __name__=='__main__':main()
