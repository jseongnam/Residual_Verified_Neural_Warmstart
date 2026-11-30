#!/usr/bin/env python3
"""Stage5 CLI. Full code; only prior server inputs/runtime are external."""
from __future__ import annotations
import argparse, contextlib, json, os, sys, traceback, zipfile
from pathlib import Path
from common5 import *


def parse():
    ap=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('action',choices=['inspect','smoke','full','precision','summarize','pack','all'])
    ap.add_argument('--project',type=Path,default=Path('/root/project/dataset/math_agent_0731'))
    ap.add_argument('--stage2-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/global_center_finalization/fresh_stage2'))
    ap.add_argument('--stage3-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/fresh_r48_matched_stage3/draw0_full'))
    ap.add_argument('--stage4-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/global_training_multiseed_stage4'))
    ap.add_argument('--out-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/numerical_robustness_stage5'))
    ap.add_argument('--chunk-size',type=int,default=250);ap.add_argument('--smoke-n',type=int,default=64)
    ap.add_argument('--mode',choices=['smoke','full'],default='full',help='precision/summarize/pack target')
    ap.add_argument('--include-predictions',action='store_true')
    ap.add_argument('--fixture',action='store_true',help='Explicitly mark synthetic CPU tests, never research results')
    ap.add_argument('--expected-n',type=int,default=10000);ap.add_argument('--expected-templates',type=int,default=28)
    a=ap.parse_args()
    for k in ('project','stage2_root','stage3_root','stage4_root','out_root'):
        setattr(a,k,getattr(a,k).expanduser().resolve())
    if min(a.chunk_size,a.smoke_n,a.expected_n,a.expected_templates)<1:ap.error('Counts must be positive')
    if not a.fixture and (a.expected_n!=10000 or a.expected_templates!=28):ap.error('Nonstandard counts require --fixture; no silent different benchmark')
    for src in (a.project,a.stage2_root,a.stage3_root,a.stage4_root):
        if a.out_root==src or src in a.out_root.parents or a.out_root in src.parents:
            ap.error('Output must be disjoint from source/input directories')
    return a


def pack(args,mode):
    root=args.out_root;out=root/f'results_to_share_stage5_{mode}.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==out or p.suffix=='.zip' or p.name.endswith('.tmp') or p.name.startswith('.'):continue
            rel=p.relative_to(root)
            if rel.parts[0] not in ('binding',mode) and p.parent!=root:continue
            if 'chunks' in rel.parts:continue
            if p.suffix=='.npz' and not args.include_predictions:continue
            if p.name.endswith('.lock'):continue
            if p.suffix in ('.json','.csv','.md','.txt','.log','.png','.svg','.npz','.gz'):
                z.write(p,rel)
        for p in sorted(Path(__file__).parent.glob('*.py')):z.write(p,'stage5_source/'+p.name)
    print('[SHARE]',out,flush=True)
    return out


def main():
    args=parse();args.out_root.mkdir(parents=True,exist_ok=True)
    if args.action=='pack':pack(args,args.mode);return
    from inputs5 import bind_all
    from sweep5 import run_sweep
    from precision_runner5 import run_precision
    from report5 import report
    with locked(args.out_root/'.stage5.lock'):
        try:
            write_json(args.out_root/'last_status.json',{'action':args.action,'status':'running'})
            p,cfg=bind_all(args)
            if args.action=='inspect':
                print('[INSPECT PASS] Inputs and dependencies match. No retraining or data generation.',flush=True)
            elif args.action=='smoke':
                run_sweep(args,p,cfg,'smoke');run_precision(args,p,cfg,'smoke');report(args,cfg,'smoke');pack(args,'smoke')
            elif args.action=='full':run_sweep(args,p,cfg,'full')
            elif args.action=='precision':run_precision(args,p,cfg,args.mode)
            elif args.action=='summarize':report(args,cfg,args.mode)
            elif args.action=='all':
                run_sweep(args,p,cfg,'full');run_precision(args,p,cfg,'full');report(args,cfg,'full');pack(args,'full')
            write_json(args.out_root/'last_status.json',{'action':args.action,'status':'ok','protocol_sha256':cfg['protocol_sha256']})
            if args.action in ('all','smoke'):pack(args,'smoke' if args.action=='smoke' else 'full')
        except BaseException as e:
            write_json(args.out_root/'last_status.json',{'action':args.action,'status':'interrupted' if isinstance(e,KeyboardInterrupt) else 'error',
                'error_type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()})
            try:pack(args,'smoke' if args.action=='smoke' else args.mode)
            except Exception:pass
            raise

if __name__=='__main__':main()
