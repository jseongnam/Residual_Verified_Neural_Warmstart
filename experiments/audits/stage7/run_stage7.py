#!/usr/bin/env python3
"""Final read-only data/root audit. No training, no method selection, no timing."""
from __future__ import annotations
import argparse,contextlib,fcntl,hashlib,json,os,sys,time,zipfile,shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from matched_core import sha_file,write_json,write_csv,ids_of,subset
from stage3_inputs import prepare,load_archive,align_reference
from audit_roots7 import *
from provenance7 import *

SEEDS=(1234,2026,3407,7777,10001)


def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest()
def record(p):
    p=Path(p);require(p.is_file(),f'Missing file: {p}')
    return {'path':str(p),'sha256':sha_file(p),'bytes':p.stat().st_size}
def check(r):require(sha_file(Path(r['path']))==r['sha256'],f'Input changed: {r["path"]}')


def stamp(path,signature):write_json(Path(str(path)+'.receipt.json'),{'signature':signature,'sha256':sha_file(path)})
def cache_read(path,signature):
    path=Path(path);rec=Path(str(path)+'.receipt.json')
    if not path.exists() or not rec.exists():return None
    rr=read_json(rec);require(rr['signature']==signature and rr['sha256']==sha_file(path),f'Cached output differs: {path}')
    return read_json(path)


@contextlib.contextmanager
def lock(path):
    with Path(path).open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another Stage7 job is using this output root.')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def raw_join(paths):
    data=[load_archive(x) for x in paths] # NPZ arrays loaded once per shard
    keys=set(data[0]);require(all(set(x)==keys for x in data),'Shard schema differs')
    out={}
    for k in keys:
        xs=[x[k] for x in data]
        if all(x.ndim and len(x)==len(d['equation_id']) for x,d in zip(xs,data)):out[k]=np.concatenate(xs)
        else:
            require(all(np.array_equal(xs[0],x) for x in xs[1:]),f'Non-row metadata differs: {k}');out[k]=xs[0]
    return out


def signature7(a):
    p=read_json(a.stage4_root/'protocol.json');complete=read_json(a.stage4_root/'evaluation_complete.json')
    require(complete['status']=='ok' and complete['protocol_sha256']==p['protocol_sha256'],'Stage4 incomplete/changed')
    require(p['policy']['selected_budget']==10 and p['policy']['tol']==1e-10,'Expected frozen B10 tau1e-10')
    for k in ('evaluator','base','benchmark','expr','complex_runtime'):check(p['sources'][k])
    for d in p['fresh_draws']:
        for r in d['shards']:check(r)
    gm=read_json(a.stage2_root/'generated/fresh_generation_manifest.json')
    gp=Path(gm['generator']);require(gp.is_file(),'Original R48 generator not present')
    require(sha_file(gp)==gm['generator_sha256'],'Generator changed since fresh generation')
    # Bind prediction bytes: no unverified archived copy or latest-model search.
    predictions=[]
    for d in range(3):
        pp=a.stage2_root/'evaluation'/f'fresh_draw_{d}_predictions.npz';predictions.append(record(pp))
        for seed in SEEDS:
            rd=a.stage4_root/'evaluation'/f'seed_{seed}'/f'draw_{d}'
            c=read_json(rd/'complete.json');pr=record(rd/'predictions.npz')
            require(c['status']=='ok' and c['predictions_sha256']==pr['sha256'],'Stage4 predictions changed')
            predictions.append(pr)
    rec={'schema':'root_provenance_stage7_v1','base_stage4_protocol':p['protocol_sha256'],
      'mode':a.mode,'scan_per_template':1 if a.mode=='smoke' else a.scan_per_template,
      'scan_grid_points':513 if a.mode=='smoke' else a.scan_grid_points,
      'expected_n':a.expected_n,'expected_templates':a.expected_templates,'smoke_n':a.smoke_n,
      'source_records':[record(Path(x['path'])) for x in p['sources'].values()],
      'generator_record':record(gp),'prediction_records':predictions,
      'paths':{k:str(getattr(a,k)) for k in ('project','stage2_root','stage4_root')},
      'code_sha256':{q.name:sha_file(q) for q in sorted(Path(__file__).parent.glob('*.py'))},
      'interpretation':'stored root labels and finite-resolution detections, not all-root certification',
      'original_success_flags_modified':False,'all_computation_offline':True}
    rec['signature']=digest(rec)
    target=a.out/'protocol.json'
    if target.exists():require(read_json(target)==rec,'Protocol changed in this output. Do not mix audits.')
    else:write_json(target,rec)
    return p,gm,rec


def source_bundle(a,p,gm):
    dst=a.out/'source_evidence';dst.mkdir(exist_ok=True);records=[];paths=[Path(gm['generator'])]
    paths+=[Path(x['path']) for x in p['sources'].values()]
    # Known relevant source files only; not a broad project/inbox scan.
    for rel in ('predict/generate_realworld_equation_testset_extended.py',
        'complex_training/generate_complex_multirepr_dataset.py',
        'complex_training/generate_global_interval_program.py'):
        q=a.project/rel
        if q.exists():paths.append(q)
    with zipfile.ZipFile(dst/'generator_runtime_sources.zip','w',zipfile.ZIP_DEFLATED) as z:
        for i,q in enumerate(dict.fromkeys(paths)):
            z.write(q,f'{i:02d}_{q.name}')
            if 'generat' in q.name or 'complex_equation_runtime' in q.name:
                records.append(extract_source_evidence(q,dst))
    write_json(dst/'extraction_manifest.json',records)
    for r in (a.stage4_root/'audit').glob('*overlap*.json'):shutil.copy2(r,dst/r.name)
    for rel in ('audit/training_data_audit.json','audit/reference_checkpoint_args.json'):
        q=a.stage4_root/rel
        if q.exists():shutil.copy2(q,dst/q.name)
    write_json(dst/'stage4_protocol_copy.json',p)
    write_json(dst/'stage2_generation_manifest_copy.json',gm)
    rows=[]
    for title,entries in (('global_model_train',p['train_shards']),('global_model_val',p['val_shards'])):
        rows.append(dict(dataset=title,n=sum(int(q['n']) for q in entries),n_files=len(entries),
              role='model fitting' if title.endswith('train') else 'checkpoint selection',
              source='actual Stage4 input manifest, not manuscript prose'))
    for title,pat,role in [('historical_r48_train','train_shard*.npz','corpus inventory, not presumed model-training set'),
            ('historical_r48_val','val_shard*.npz','rescue-policy validation'),
            ('historical_r48_test','test_shard*.npz','method-development/ablation evidence')]:
        d=Path(gm['original_data']);sh=sorted(d.glob(pat));n=0
        for q in sh:
            with np.load(q,allow_pickle=False) as z:n+=len(z['equation_id'])
        rows.append(dict(dataset=title,n=n,n_files=len(sh),role=role,source='existing R48 corpus shards'))
    for d in p['fresh_draws']:
        rows.append(dict(dataset=f'fresh_draw_{d["draw_id"]}_test',n=d['n'],n_files=len(d['shards']),
                    role='confirmation then fixed-protocol robustness; no method reselection',source='Stage4 fresh-draw manifest'))
    write_csv(dst/'dataset_roles.csv',rows)


def main_audit(a,p,gm,rec):
    sig=rec['signature'];summaries=[];matches=[];dist=[];ranges=[];gates=0
    for did in range(3):
        ctx=prepare(SimpleNamespace(stage2_root=a.stage2_root,frozen_policy=Path(p['frozen_policy_record']['path']),
            project=a.project,evaluator=Path(p['sources']['evaluator']['path']),benchmark=Path(p['sources']['benchmark']['path']),
            draw=did,out=a.out/'binding'/f'draw_{did}',mode='full',expected_n=a.expected_n,smoke_samples=a.smoke_n))
        require(ctx['manifest']['template_count']==a.expected_templates,'Unexpected template count; do not conflate PC-Root20 and R48')
        paths=[Path(x['path']) for x in next(x for x in p['fresh_draws'] if int(x['draw_id'])==did)['shards']]
        raw=raw_join(paths);require(ids_of(raw)==ids_of(ctx['spec']),'Raw shard order differs from runtime')
        meta=read_json(paths[0].parent/'manifest.json');write_json(a.out/f'draw_{did}_manifest_copy.json',meta)
        if did==0:write_csv(a.out/'source_evidence'/'r48_template_definitions.csv',templates_table(meta))
        indices=np.arange(len(ctx['center']))
        if a.mode=='smoke':
            # All families represented when possible; never select by solver outcome.
            selected=stratified_rows(ids_of(raw),raw['template_id'],did,2)
            indices=np.array(selected[:a.smoke_n],np.int64)
        rs=subset(ctx['spec'],indices);rr=subset(raw,indices);lo=ctx['lo'][indices];hi=ctx['hi'][indices]
        labels,summary,lists=labels_audit(ctx['ev'],rs,rr,lo,hi,ctx['tol'])
        write_csv(a.out/f'draw_{did}_root_labels.csv',labels)
        summary.update(draw_id=did,generator_seed=ctx['draw_seed']);summaries.append(summary)
        # Preserve raw alias evidence: do not silently assume both fields mean x.
        aliases={}
        if 'global_roots_all' in rr and 'roots_all' in rr:
            aliases['global_roots_all_equals_roots_all']=bool(np.array_equal(rr['global_roots_all'],rr['roots_all'],equal_nan=True))
        if 'global_root_count' in rr and 'root_count' in rr:
            aliases['global_root_count_equals_root_count']=bool(np.array_equal(rr['global_root_count'],rr['root_count']))
        summary.update(aliases)
        for tid in np.unique(rr['template_id']):
            xx=[q for q in labels if q['template_id']==tid]
            for k,v in sorted(Counter(q['stored_root_count'] for q in xx).items()):
                dist.append(dict(draw_id=did,template_id=int(tid),stored_root_count=k,n=v,denominator=len(xx),fraction=v/len(xx)))
        ranges+=empirical_parameter_table(rr,meta,f'draw_{did}_{a.mode}')
        units=[('frozen_reference',ctx['reference'])]
        for seed in SEEDS:
            ar=load_archive(a.stage4_root/'evaluation'/f'seed_{seed}'/f'draw_{did}'/'predictions.npz')
            units.append((f'seed_{seed}',align_reference(ar,ids_of(ctx['spec']))))
        for name,ar in units:
            pr,ps=prediction_audit(ctx['ev'],rs,rr,lo,hi,subset(ar,indices),lists,ctx['tol'],name)
            for q in ps:q.update(draw_id=did)
            matches+=ps;gates+=ps[0]['gate_disagreement_count']
            write_csv(a.out/f'draw_{did}_{name}_root_matching.csv',pr)
        write_json(a.out/f'draw_{did}_root_summary.json',summary)
        scan_records=[];n_each=rec['scan_per_template']
        chosen=stratified_rows(ids_of(rr),rr['template_id'],did,n_each)
        cache=a.out/'scan_cache';cache.mkdir(exist_ok=True)
        for counter,i in enumerate(chosen,1):
            dst=cache/f'draw_{did}_row_{int(indices[i]):06d}.json';q=cache_read(dst,sig)
            if q is None:
                q=detect_sampled_roots(ctx['ev'],subset(rs,np.array([i])),float(lo[i]),float(hi[i]),lists[i],rec['scan_grid_points'],ctx['tol'])
                q.update(draw_id=did,equation_id=ids_of(rr)[i],template_id=int(rr['template_id'][i]),original_row=int(indices[i]))
                write_json(dst,q);stamp(dst,sig)
            scan_records.append(q)
            if counter%10==0 or counter==len(chosen):print(f'[ROOT SCAN draw{did}] {counter}/{len(chosen)}',flush=True)
        write_json(a.out/f'draw_{did}_independent_scan.json',scan_records)
        print(f'[ROOT AUDIT draw{did}] n={len(rs["equation_id"])} stored mean={summary["stored_root_count_mean"]:.4f}',flush=True)
    write_json(a.out/'root_count_summary.json',summaries)
    write_csv(a.out/'root_count_by_template.csv',dist)
    write_csv(a.out/'multiple_root_acceptance.csv',matches)
    write_csv(a.out/'source_evidence'/'observed_parameter_ranges.csv',ranges)
    # Original flags are never changed. Gate differences block a clean completion
    # verdict, rather than being hidden behind root-label matching.
    write_json(a.out/'numerical_recheck_status.json',{'gate_disagreements':gates,'stored_flags_modified':False})
    return summaries,matches,gates


def definition_overlap(a,p,gm,signature):
    """Exact raw equation-defining records only, excluding labels and local IDs."""
    output=a.out/'definition_overlap.json';prior=cache_read(output,signature)
    if prior is not None:print('[REUSE] exact defining-field overlaps',flush=True);return prior
    groups={};examples=[];info=[]
    orig=Path(gm['original_data'])
    entries=[(f'historical_{s}',sorted(orig.glob(f'{s}_shard*.npz'))) for s in ('train','val','test')]
    entries += [(f'fresh_draw_{d["draw_id"]}_test',[Path(x['path']) for x in d['shards']]) for d in p['fresh_draws']]
    if a.mode=='smoke':
        write_json(output,{'status':'not_run_in_smoke','reason':'full defining-field overlap scans are performed only in full mode'});return None
    for name,paths in entries:
        seen=set();n=0;dups=0
        for path in paths:
            raw=load_archive(path)
            for i in range(len(raw['equation_id'])):
                h=exact_definition_fingerprint(raw,i);dups+=h in seen;seen.add(h);n+=1
            print(f'[DEFINITION HASH] {name} rows={n}',flush=True)
        for before,old in groups.items():
            common=seen&old
            if common:examples.append({'a':before,'b':name,'examples':sorted(common)[:10]})
            info.append({'a':before,'b':name,'exact_defining_field_overlap':len(common)})
        groups[name]=seen
        info.append({'a':name,'b':name,'n':n,'unique_definitions':len(seen),'within_set_duplicates':int(dups)})
    payload={'status':'checked','comparisons':info,'overlap_examples':examples,
        'identity_fields':'active additive atoms, bias, affine parameters, valid bounds',
        'excluded_fields':'equation_id, template labels, roots, targets, proxy coefficients, sampled outputs',
        'algebraic_equivalence_certified':False,'statistical_independence_certified':False,
        'training_corpus_overlap':'separate Stage4 active-prefix/affine audit copied to source_evidence, not algebraic-equivalence proof'}
    write_json(output,payload);stamp(output,signature);return payload


def report(a,summaries,gates):
    rows=['# Stage 7: root-label and source audit','',
      'This is offline analysis. No models, seeds, tolerances, solver outputs or previous data were changed.',
      'Stored-label counts and independently detected candidates are NOT certified counts of all mathematical roots.','',
      '|Draw|N|Mean stored labels|Stored range|Multiple-label fraction|',
      '|---|---:|---:|---:|---:|']
    for x in summaries:rows.append(f'|{x["draw_id"]}|{x["n"]}|{x["stored_root_count_mean"]:.4f}|{x["stored_root_count_min"]}–{x["stored_root_count_max"]}|{x["stored_multiple_root_fraction"]:.4%}|')
    rows+=['','## Acceptance semantics',
      'A finite in-domain candidate satisfying the direct float64 residual criterion is accepted irrespective of which stored root is closest. Root labels are used only for offline diagnostics, never as a success requirement.',
      'Position-matching tolerances 1e-6, 1e-5 and 1e-4 are auxiliary and do not replace the residual tolerance 1e-10.',
      f'Recomputed success disagreements: {gates}. Any nonzero value requires review before final submission.','',
      '## Source interpretation',
      'source_evidence/r48_template_definitions.csv reproduces the actual manifest definitions. observed_parameter_ranges.csv is empirical, not a sampling specification.',
      '*_sampling_expressions.csv contains literal generator call expressions and branch context. Read the accompanying full numbered source to establish dependencies, derived targets, conditional rejection, and parameter ranges.',
      'The current R48 has 28 synthetic templates. Do not substitute the legacy PC–Root20 20-family list or label it physical field data.',
      'The source archive and full generation functions must be reviewed when compiling the final Supplement; extraction does not itself certify the manuscript.',
      '## Independent scan',
      'Fixed hash-selected rows per template are searched with function sign brackets and stationary-point checks separated at known atom poles/domain boundaries. The scan does not use stored roots as starting guesses and is finite resolution. A missing label match can mean a missed root or an inaccurate label; a detected extra candidate requires review, not automatic relabeling.',
      '## Remaining editorial work',
      'Reconcile the problem scope/title, primary global-only algorithm, historical global-local ablations, actual datasets, all Stage1–6 numerical tables, and answer each reviewer individually. No acceptance probability is inferred.']
    (a.out/'ROOT_AND_PROTOCOL_REPORT.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')


def pack(a):
    target=a.out_root/f'results_to_share_stage7_{a.mode}.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for q in sorted(a.out.rglob('*')):
            if q.is_file() and not q.name.endswith('.lock'):z.write(q,q.relative_to(a.out_root))
        for q in sorted(Path(__file__).parent.rglob('*')):
            if q.is_file() and '__pycache__' not in q.parts:z.write(q,'stage7_source/'+str(q.relative_to(Path(__file__).parent)))
    print('[SHARE]',target,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['inspect','smoke','full','all','pack'])
    ap.add_argument('--project',type=Path,default=Path('/root/project/dataset/math_agent_0731'))
    ap.add_argument('--stage2-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/global_center_finalization/fresh_stage2'))
    ap.add_argument('--stage4-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/global_training_multiseed_stage4'))
    ap.add_argument('--out-root',type=Path,default=Path('/root/project/dataset/rvnws_revision/results/root_protocol_stage7'))
    ap.add_argument('--scan-per-template',type=int,default=4)
    ap.add_argument('--scan-grid-points',type=int,default=4097)
    ap.add_argument('--expected-n',type=int,default=10000)
    ap.add_argument('--expected-templates',type=int,default=28)
    ap.add_argument('--smoke-n',type=int,default=64)
    a=ap.parse_args()
    require(a.scan_per_template>=1 and a.scan_grid_points>=33,'Invalid fixed scan settings')
    for k in ('project','stage2_root','stage4_root','out_root'):setattr(a,k,getattr(a,k).expanduser().absolute())
    a.mode='smoke' if a.action=='smoke' else 'full';a.out=a.out_root/a.mode;a.out.mkdir(parents=True,exist_ok=True)
    if a.action=='pack':pack(a);return
    with lock(a.out_root/'stage7.lock'):
        try:
            p,gm,cfg=signature7(a);source_bundle(a,p,gm)
            if a.action=='inspect':
                print('[INSPECT PASS] source/prediction bindings verified. No numerical audit has run.');pack(a);return
            done=a.out/'complete.json'
            prev=cache_read(done,cfg['signature'])
            if prev is not None:print('[REUSE] Completed audit');pack(a);return
            summ,matches,gates=main_audit(a,p,gm,cfg)
            overlap=definition_overlap(a,p,gm,cfg['signature']);report(a,summ,gates)
            findings=[]
            if gates:findings.append('recomputed_acceptance_disagreement')
            if overlap and overlap.get('overlap_examples'):findings.append('defining_field_overlap')
            for s in summ:
                if s['n_equations_with_invalid_label_slots']:findings.append(f'draw{s["draw_id"]}:invalid_label_slots')
            scans=[]
            for did in range(3):scans+=read_json(a.out/f'draw_{did}_independent_scan.json')
            if any(q['detected_not_near_stored'] for q in scans):findings.append('scan_detected_candidates_not_matching_stored_labels')
            status={'status':'completed_with_findings' if findings else 'ok','review_findings':findings,
              'mode':a.mode,'draws':3,'predictions_analyzed':18,'scan_equations':len(scans),
              'original_results_modified':False,'full_root_count_certified':False,'completed_unix':time.time()}
            write_json(done,status);stamp(done,cfg['signature']);pack(a)
            print('[DONE]',status['status'])
        except Exception as e:
            write_json(a.out/'last_error.json',{'type':type(e).__name__,'message':str(e)});pack(a);raise

if __name__=='__main__':main()
