"""Read-only root-label and multiple-solution audit. Never modifies solver outputs.

Counts are *stored labels* or *numerically detected candidates*, not a proof
that all real roots have been isolated. Root matching is auxiliary, never an
acceptance condition. Scalars retain exact uint64 IDs as decimal strings.
"""
from __future__ import annotations
import hashlib, json, math
from collections import Counter
import numpy as np
from scipy.optimize import brentq
from matched_core import accepted, subset, ids_of, IntegrityError


def require(ok, msg):
    if not ok: raise IntegrityError(msg)


def clusters(xs, atol=1e-7):
    """Sorted, representative-based absolute-distance clustering (not transitive)."""
    out=[]
    for x in sorted(float(v) for v in xs if np.isfinite(v)):
        if not out or abs(x-out[-1])>atol: out.append(x)
    return out


def distance(x, candidates):
    if not math.isfinite(float(x)) or not len(candidates): return math.inf
    return min(abs(float(x)-float(v)) for v in candidates)


def label_arrays(raw):
    # Global x labels take precedence ONLY when explicitly present. Keep both
    # representations in raw source exports and audit their equality separately.
    rk='global_roots_all' if 'global_roots_all' in raw else 'roots_all'
    ck='global_root_count' if 'global_root_count' in raw else 'root_count'
    require(rk in raw and ck in raw,'Root-label arrays missing')
    r=np.asarray(raw[rk],np.float64);c=np.asarray(raw[ck])
    require(r.ndim==2 and c.shape==(r.shape[0],),'Bad root/count shapes')
    require(np.isfinite(c).all() and np.all(c==np.floor(c)),'Noninteger root_count')
    c=c.astype(np.int64)
    require(np.all((c>=0)&(c<=r.shape[1])),'root_count exceeds storage capacity')
    return r,c,rk,ck


def eval_points(ev,spec,x,derivative=False):
    fn=ev.evaluate_derivative if derivative else ev.evaluate_equation
    with np.errstate(all='ignore'):
        y=np.asarray(fn(spec,np.asarray(x,np.float64)),np.float64)
    require(y.shape==np.asarray(x).shape, f'Unexpected evaluator shape {y.shape}')
    return y


def labels_audit(ev,spec,raw,lo,hi,tol=1e-10):
    roots,counts,rk,ck=label_arrays(raw);n=len(counts)
    require(n==len(spec['equation_id']), 'Raw/spec row mismatch')
    fam=np.asarray(raw['template_id']);ids=ids_of(spec)
    residual=np.full_like(roots,np.nan)
    # Each stored member is loaded once. Only finite, active, in-domain labels
    # are evaluated; padded NaN slots are never converted to integer centers.
    active=np.arange(roots.shape[1])[None,:]<counts[:,None]
    inside=active & np.isfinite(roots)&(roots>=lo[:,None])&(roots<=hi[:,None])
    for j in range(roots.shape[1]):
        ix=np.flatnonzero(inside[:,j])
        if len(ix): residual[ix,j]=np.abs(eval_points(ev,subset(spec,ix),roots[ix,j]))
    nearest=raw.get('nearest_global_root',raw.get('root_nearest',np.full(n,np.nan)))
    records=[];lists=[]
    for i in range(n):
        valid=clusters(roots[i,inside[i]])
        lists.append(valid)
        rr=residual[i,inside[i]]
        verified=clusters(roots[i,inside[i] & np.isfinite(residual[i]) & (residual[i]<=tol)])
        records.append(dict(equation_id=ids[i],template_id=int(fam[i]),
          stored_root_count=int(counts[i]),stored_capacity=int(roots.shape[1]),
          active_nonfinite_labels=int((active[i]&~np.isfinite(roots[i])).sum()),
          finite_out_of_domain_labels=int((active[i]&np.isfinite(roots[i])&~inside[i]).sum()),
          distinct_finite_in_domain_stored_labels=len(valid),
          duplicate_stored_label_slots=int(inside[i].sum()-len(valid)),
          labels_verified_at_primary_tol=len(verified),
          labels_failing_primary_tol=int(np.count_nonzero(~np.isfinite(rr)|(rr>tol))),
          labels_at_capacity=bool(counts[i]==roots.shape[1]),
          stored_label_residual_max=float(np.max(rr)) if len(rr) else None,
          nearest_target_distance_to_label_list=distance(nearest[i],valid),
          total_real_root_count_certified=False))
    s=dict(n=n,roots_field=rk,count_field=ck,stored_capacity=int(roots.shape[1]),
      primary_label_check_tol=tol,position_merge_atol=1e-7,
      stored_root_count_min=int(counts.min()),stored_root_count_max=int(counts.max()),
      stored_root_count_mean=float(counts.mean()),
      stored_root_count_histogram={str(k):v for k,v in sorted(Counter(counts.tolist()).items())},
      stored_one_root_fraction=float(np.mean(counts==1)),stored_multiple_root_fraction=float(np.mean(counts>1)),
      n_root_labels_evaluated=int(inside.sum()),
      n_equations_with_invalid_label_slots=sum(r['active_nonfinite_labels']>0 or r['finite_out_of_domain_labels']>0 for r in records),
      n_equations_with_label_gate_failures=sum(r['labels_failing_primary_tol']>0 for r in records),
      n_at_storage_capacity=int(np.count_nonzero(counts==roots.shape[1])),
      count_semantics='generator-stored labels; not certified total real-root enumeration')
    return records,s,lists


def prediction_audit(ev,spec,raw,lo,hi,arr,labels,tol,name):
    ids=ids_of(spec);got=ids_of(arr)
    require(len(got)==len(set(got)) and set(got)==set(ids),f'{name}: prediction IDs differ')
    pos={x:i for i,x in enumerate(got)};ix=np.array([pos[x] for x in ids],np.int64)
    x=np.asarray(arr['x_final'],float)[ix];r=np.asarray(arr['residual'],float)[ix]
    success=np.asarray(arr['success'],bool)[ix]
    require(np.array_equal(success,accepted(x,r,lo,hi,tol)),f'{name}: stored gate inconsistent')
    recomputed=np.full(len(x),np.inf);finite=np.isfinite(x)&(x>=lo)&(x<=hi)
    good=np.flatnonzero(finite)
    if len(good): recomputed[good]=np.abs(eval_points(ev,subset(spec,good),x[good]))
    now=accepted(x,recomputed,lo,hi,tol)
    target=np.asarray(raw.get('nearest_global_root',raw.get('root_nearest',np.full(len(x),np.nan))),float)
    counts=label_arrays(raw)[1];rows=[]
    for i in range(len(x)):
        rows.append(dict(equation_id=ids[i],template_id=int(raw['template_id'][i]),
          method=name,x_final=float(x[i]),stored_success=bool(success[i]),
          audit_recomputed_success=bool(now[i]),acceptance_disagreement=bool(now[i]!=success[i]),
          stored_residual=float(r[i]),audit_recomputed_residual=float(recomputed[i]),
          stored_root_count=int(counts[i]),nearest_stored_label_distance=distance(x[i],labels[i]),
          distance_to_designated_target=abs(float(x[i])-float(target[i])) if np.isfinite(x[i]) and np.isfinite(target[i]) else math.inf))
    out=[]
    for eps in (1e-6,1e-5,1e-4):
        match=np.array([q['nearest_stored_label_distance']<=eps for q in rows])
        targetmatch=np.array([q['distance_to_designated_target']<=eps for q in rows])
        out.append(dict(method=name,n=len(x),stored_success_count=int(success.sum()),
          audit_recomputed_success_count=int(now.sum()),gate_disagreement_count=int(np.count_nonzero(now!=success)),
          match_atol=eps,accepted_matching_any_stored_label=int(np.sum(success&match)),
          accepted_not_near_any_stored_label=int(np.sum(success&~match)),
          accepted_matching_other_not_designated_label=int(np.sum(success&match&~targetmatch)),
          label_match_used_for_acceptance=False,original_flags_modified=False))
    return rows,out


def exact_definition_fingerprint(raw,i):
    """Definition-only hash: active atom coefficients+affine+bounds; no labels/IDs.
    This is NOT algebraic-equivalence detection (term reorder is different).
    """
    if 'program_source_kind' in raw:
        require(int(raw['program_source_kind'][i])==0,'Definition hashing only supports source-0 R48')
    if 'equation_kind' in raw:
        require(int(raw['equation_kind'][i])==0,'Complex/native source cannot use additive signature')
    nt=int(raw['n_terms'][i]);require(0<=nt<=np.asarray(raw['atom_type']).shape[1],'Bad active term count')
    h=hashlib.sha256(b'R48-active-additive-f64-v1\0')
    values=[('n_terms',np.array([nt],dtype='<i8'))]
    for k in ('bias','affine_a','affine_b','valid_x_lo','valid_x_hi'):
        require(k in raw,f'Missing definition field: {k}')
        values.append((k,np.array([raw[k][i]],dtype='<f8')))
    for k in ('atom_type','atom_coef','atom_p1','atom_p2'):
        dtype='<i8' if k=='atom_type' else '<f8'
        values.append((k,np.array(raw[k][i,:nt],dtype=dtype)))
    for key,a in values:
        # Raw validity bounds may legitimately be +/-inf before the runtime
        # intersects them with the paper/global domain. Keep those infinities
        # as part of the exact stored definition instead of rejecting the row.
        if key in ('valid_x_lo','valid_x_hi'):
            require(not np.isnan(a).any(), f'NaN active defining bound: {key}')
        else:
            require(np.isfinite(a).all(),f'Nonfinite active defining coefficient: {key}')
        if a.dtype.kind=='f':
            a[a==0]=0.0 # canonicalize +/-0 only
        h.update(key.encode()+b'\0');h.update(a.tobytes())
    return h.hexdigest()


def stratified_rows(ids,family,draw_id,per_family):
    out=[]
    for f in np.unique(family):
        inds=np.flatnonzero(family==f)
        order=sorted(inds,key=lambda i:hashlib.sha256(f'stage7:{draw_id}:{ids[i]}'.encode()).digest())
        out.extend(order[:per_family])
    return sorted(out)


def domain_breakpoints(row,lo,hi):
    """Known real poles/log/sqrt boundaries of active additive atoms in x units."""
    a=float(row['affine_a'][0]);b=float(row['affine_b'][0]);pts=[]
    if a==0:return pts
    for j in range(int(row['n_terms'][0])):
        typ=int(row['atom_type'][0,j]);p=float(row['atom_p1'][0,j]);coef=float(row['atom_coef'][0,j])
        if coef==0:continue
        zs=[]
        if typ in (4,5,10) and p!=0:zs=[-1/p]
        if typ==6 and p<0:zs=[-math.sqrt(-1/p),math.sqrt(-1/p)]
        for z in zs:
            x=(z-b)/a
            if lo<x<hi:pts.append(x)
    return clusters(pts,1e-12)


def detect_sampled_roots(ev,row,lo,hi,stored,grid_n=4097,tol=1e-10):
    """Independent scan diagnostic, NOT complete isolation or certification.

    No stored labels are used as initial guesses. Sign-change f brackets and
    stationary df brackets are checked; known poles partition the scan.
    Returns residual-verified FLOAT64 candidates, not mathematical certificates.
    """
    work={'diagnostic_f_points':0,'diagnostic_df_points':0,'bracket_failures':0}
    def vals(xs,df=False):
        xs=np.asarray(xs,float).reshape(1,-1)
        work['diagnostic_df_points' if df else 'diagnostic_f_points']+=xs.size
        return eval_points(ev,row,xs,df)[0]
    def f(x): return float(vals([x])[0])
    def df(x):return float(vals([x],True)[0])
    def gate(x):
        if not np.isfinite(x) or not lo<=x<=hi:return False
        y=f(x);return np.isfinite(y) and abs(y)<=tol
    cuts=[lo]+domain_breakpoints(row,lo,hi)+[hi];found=[];zero_mesh=0
    for si,(l,r) in enumerate(zip(cuts[:-1],cuts[1:])):
        if si:l=float(np.nextafter(l,r))
        if si<len(cuts)-2:r=float(np.nextafter(r,l))
        if not l<r:continue
        xs=np.linspace(l,r,grid_n);ys=vals(xs);ds=vals(xs,True)
        zidx=np.flatnonzero(np.isfinite(ys)&(ys==0));zero_mesh+=len(zidx)
        # Large exact-zero plateaus need a separate interpretation, not hundreds
        # of alleged distinct isolated roots from the mesh.
        if len(zidx)<=4:
            for j in zidx:
                if gate(xs[j]):found.append(float(xs[j]))
        for v,fun,is_df in ((ys,f,False),(ds,df,True)):
            ii=np.flatnonzero(np.isfinite(v[:-1])&np.isfinite(v[1:])&(np.signbit(v[:-1])!=np.signbit(v[1:])))
            for j in ii:
                try:
                    x=brentq(fun,float(xs[j]),float(xs[j+1]),xtol=1e-13,rtol=1e-14,maxiter=150)
                    if gate(x):found.append(float(x))
                except (ValueError,RuntimeError,FloatingPointError,OverflowError):work['bracket_failures']+=1
        # Exact stationary mesh nodes can detect a touching root without a df sign bracket.
        di=np.flatnonzero(np.isfinite(ds)&(ds==0))
        if len(di)<=4:
            for j in di:
                if gate(xs[j]):found.append(float(xs[j]))
    found=clusters(found)
    return dict(detected_candidates=found,detected_count=len(found),stored_label_count=len(stored),
        detected_not_near_stored=sum(distance(x,stored)>1e-5 for x in found),
        stored_not_near_detected=sum(distance(x,found)>1e-5 for x in stored),
        exact_zero_mesh_nodes=zero_mesh,possible_zero_plateau=zero_mesh>4,
        position_match_atol=1e-5,known_internal_breakpoints=cuts[1:-1],
        grid_points_per_continuity_segment=grid_n,total_real_root_count_certified=False,
        stored_labels_used_as_seeds=False,**work)
