"""Offline high-precision audits and source-preserving traces, never solver rescue."""
from __future__ import annotations
import gzip, json, math
from pathlib import Path
import numpy as np
from common5 import *
from high_precision5 import audit_point,polish_label
from inputs5 import bind_draw,load_units
from matched_core import CountedRuntime,Meter,subset,ladder,offsets10,json_safe


class TraceRuntime(CountedRuntime):
    def __init__(self,ev):super().__init__(ev);self.events=[];self.attempt=0
    def _call(self,kind,fn,spec,x,*args,**kwargs):
        phase=self.active.phase if self.active else None
        event={'kind':kind,'phase':phase,'attempt':self.attempt,'x':np.asarray(x).reshape(-1).tolist()}
        try:
            y=super()._call(kind,fn,spec,x,*args,**kwargs)
            event['y']=y.reshape(-1).tolist();return y
        except BaseException as e:
            event['error']=type(e).__name__+': '+str(e);raise
        finally:
            # Trace-only diagnostics; these computations never enter online Nf.
            try:
                from diagnostics5 import terms64
                xx=np.asarray(x,dtype=np.float64)
                if xx.size==1:
                    _,_,clips,_,bad=terms64(spec,xx.reshape(-1))
                    event['guard_saturated_atoms']=int(clips[0])
                    event['atom_domain_invalid']=bool(bad[0])
            except Exception as err:
                event['trace_annotation_error']=str(err)
            self.events.append(event)


def targets_from_job(meta,a):
    reasons={}
    def add(ix,reason):
        for i in ix:reasons.setdefault(int(i),set()).add(reason)
    tau=float(meta['tol'])
    if tau==1e-10:
        add(np.flatnonzero(~a['success'].astype(bool)),'all_global_failures_at_base_tolerance')
        for family in np.unique(a['family_id']):
            cand=np.flatnonzero((a['family_id']==family)&a['success'].astype(bool))
            cand=sorted(cand,key=lambda i:hashlib.sha256(f'hp5:{meta["method"]}:{meta["draw_id"]}:{int(a["source_row_index"][i])}'.encode()).digest())[:4]
            add(cand,'fixed_hash_success_sample_by_template')
    ok=np.flatnonzero(a['success'].astype(bool))
    near=ok[np.argsort(a['residual'][ok],kind='stable')[-8:]]
    add(near,'largest_accepted_residual_at_this_tolerance')
    add(np.flatnonzero(a['final_clipped_atom_count']>0),'all_final_guard_saturation')
    return [(i,'|'.join(sorted(r))) for i,r in sorted(reasons.items())]


def trace_failure(ctx,unit,source_row,expected,out):
    if out.exists() and verified_file(out):return
    rs=subset(ctx['spec'],np.asarray([source_row],np.int64));lo,hi=ctx['lo'][source_row],ctx['hi'][source_row]
    meter=Meter(rs,lo,hi);center=float(unit['center'][source_row]);attempts=[]
    with TraceRuntime(ctx['ev']) as rt:
        def solver(fn,x0,l,h,t,m):
            rt.attempt+=1
            answer=ctx['bm'].safeguarded_newton(fn,x0,l,h,t,m)
            attempts.append({'attempt':rt.attempt,'x0':float(x0),'returned_x':float(answer[0]),
                             'returned_residual':float(answer[1]),'solver_reported_iterations':int(answer[2])})
            return answer
        r=ladder(rt,solver,meter,offsets10(center,(lo+hi)/2),[10],1e-10,ctx['maxiter'])[10]
        r['nf_total_accounted']=r['nf_search']+r['nf_correction']+r['nf_verification']
        for k in COMPARE_KEYS:require(eq(r[k],expected[k]),f'Failure-trace replay changed {k}; row={source_row}')
        obj={'role':'offline unchanged-solver diagnostic trace','method':unit['name'],
             'draw_id':ctx['manifest']['draw_id'],'equation_id':ids_of(rs)[0],
             'global_center':center,'result':r,'attempts':attempts,'function_calls':rt.events,
             'no_interpretation_of_break_cause_without_call_evidence':True}
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_name(out.name+'.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8') as f:json.dump(json_safe(obj),f,ensure_ascii=False)
    os.replace(tmp,out);stamp(out)


def run_precision(args,p,cfg,mode):
    root=args.out_root/mode
    require((root/'sweep_complete.json').is_file(),'Run the corresponding sweep before precision')
    require(read_json(root/'sweep_complete.json')['protocol_sha256']==cfg['protocol_sha256'],'Sweep protocol mismatch')
    hp=root/'high_precision';hp.mkdir(parents=True,exist_ok=True)
    rows=[];root_rows=[];targets=[]
    for did in DRAWS:
        ctx=bind_draw(args,p,did);units=[u for u in load_units(args,p,ctx,did) if u['role']!='deterministic_baseline']
        labels=None;failure_eq=set()
        for unit in units:
            for tol in TOLS:
                name=job_name(unit['name'],did,tol);jd=root/'jobs'/name
                a=read_npz(jd/'predictions.npz');meta=read_json(jd/'job.json')['meta']
                for pos,reason in targets_from_job(meta,a):
                    i=int(a['source_row_index'][pos]);eid=ids_of({'equation_id':a['equation_id'][pos:pos+1]})[0]
                    info={**meta,'equation_id':eid,'source_row_index':i,'template_id':int(a['family_id'][pos]),'selection_reason':reason}
                    # A cache identity includes method, draw, tolerance and the exact final point.
                    key=digest({'job':name,'row':i,'x':float(a['x_final'][pos]).hex()})
                    path=hp/'points'/f'{key}.json'
                    if verified_file(path):row=read_json(path)
                    else:
                        result=audit_point(subset(ctx['spec'],np.asarray([i],np.int64)),a['x_final'][pos],a['residual'][pos],
                            bool(a['success'][pos]),tol,ctx['lo'][i],ctx['hi'][i])
                        row={**info,**result};write_json(path,row);stamp(path)
                    rows.append(row);targets.append(info)
                    if len(rows)%100==0:print(f'[HP] audited/reused {len(rows)} selected outputs',flush=True)
                if tol==1e-10:
                    for pos in np.flatnonzero(~a['success'].astype(bool)):
                        i=int(a['source_row_index'][pos]);failure_eq.add(i)
                        expected={k:a[k][pos] for k in COMPARE_KEYS}
                        out=hp/'traces'/f'{unit["name"]}__draw{did}__row{i:06d}.json.gz'
                        trace_failure(ctx,unit,i,expected,out)
        if failure_eq:
            # The corrector and seed selector never receive these labels.
            paths=[r['path'] for r in ctx['manifest']['shards']]
            labels=ctx['ev'].load_test_data(paths,max_samples=0)
            require(ids_of(labels)==ids_of(ctx['spec']),'Offline labels lost row alignment')
            for i in sorted(failure_eq):
                rp=hp/'roots'/f'draw{did}_row{i:06d}.json'
                if verified_file(rp):records=read_json(rp)
                else:
                    info={'draw_id':did,'equation_id':ids_of(subset(ctx['spec'],np.asarray([i])))[0],
                          'source_row_index':i,'template_id':int(ctx['family'][i])}
                    nr=int(labels['root_count'][i]);records=[]
                    for j,value in enumerate(labels['roots_all'][i,:nr]):
                        if not np.isfinite(value):continue
                        try:r=polish_label(subset(ctx['spec'],np.asarray([i])),float(value),ctx['lo'][i],ctx['hi'][i])
                        except (ValueError,ZeroDivisionError,OverflowError,ArithmeticError) as e:r={'status':type(e).__name__+': '+str(e)}
                        records.append({**info,'stored_root_index':j,'stored_root_float64':float(value),**r})
                    if not records:records=[{**info,'status':'no_finite_stored_root_label','original_success_never_modified':True}]
                    write_json(rp,records);stamp(rp)
                root_rows.extend(records)
                print(f'[HP ROOT DIAGNOSTIC] draw={did} row={i} labels={len(records)}',flush=True)
    write_csv(hp/'point_audit.csv',rows);write_csv(hp/'targets.csv',targets);write_csv(hp/'stored_root_diagnostics.csv',root_rows)
    groups={}
    for r in rows:
        g=groups.setdefault((r['method'],r['draw_id'],r['tol']),{'method':r['method'],'draw_id':r['draw_id'],'tol':r['tol'],
            'selected_outputs':0,'float64_accepted_selected':0,'float64_pass_guarded_hp_fail':0,
            'float64_pass_unclipped_hp_fail':0,'guard_saturated_selected':0,'precision_consistency_not_passed':0,
            'selected_sample_not_unbiased_population_rate':True})
        g['selected_outputs']+=1;g['float64_accepted_selected']+=int(r['float64_abs_gate'])
        g['float64_pass_guarded_hp_fail']+=int(r.get('float64_pass_but_guarded_hp_fail',False))
        g['float64_pass_unclipped_hp_fail']+=int(r.get('float64_pass_but_mathematical_hp_fail',False))
        g['guard_saturated_selected']+=int(r.get('guard_saturation_count',0)>0)
        g['precision_consistency_not_passed']+=int(not (r.get('guarded_precision_agreement',False) and r.get('mathematical_precision_agreement',False)))
    write_csv(hp/'audit_summary.csv',list(groups.values()))
    write_json(hp/'complete.json',{'status':'ok','mode':mode,'n_selected_output_audits':len(rows),
        'n_stored_root_diagnostics':len(root_rows),'protocol_sha256':cfg['protocol_sha256'],
        'changes_to_original_results':False,'arbitrary_precision_not_interval_certification':True})
