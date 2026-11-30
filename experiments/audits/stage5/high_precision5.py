"""Independent arbitrary-precision reconstruction of the stored additive equation.

NOT a rigorous interval certificate. Stored IEEE coefficients are interpreted as
exact binary numbers; hidden pre-storage parameters cannot be recovered.
"""
from __future__ import annotations
import math
import numpy as np
from mpmath import mp


def exact(v):
    if hasattr(v,'_mpf_'):return mp.mpf(v)
    if isinstance(v,(int,np.integer)):return mp.mpf(int(v))
    if isinstance(v,str):return mp.mpf(v)
    f=float(v)
    if not math.isfinite(f):return mp.mpf(f)
    a,b=f.as_integer_ratio()
    return mp.mpf(a)/mp.mpf(b)


def _evaluate(row,x,guarded):
    x=exact(x)
    if not mp.isfinite(x):raise ValueError('nonfinite x')
    aa=exact(np.asarray(row['affine_a']).reshape(-1)[0]);bb=exact(np.asarray(row['affine_b']).reshape(-1)[0])
    bias=exact(np.asarray(row['bias']).reshape(-1)[0]);z=aa*x+bb
    n=int(np.asarray(row['n_terms']).reshape(-1)[0]);tv=[bias];dv=[];clip_count=0
    ty=np.asarray(row['atom_type']).reshape(-1);c=np.asarray(row['atom_coef']).reshape(-1)
    p=np.asarray(row['atom_p1']).reshape(-1);q=np.asarray(row['atom_p2']).reshape(-1)
    for j in range(n):
        atom=int(ty[j]);cj=exact(c[j]);p1=exact(p[j]);p2=exact(q[j]);u=p1*z;scale=mp.mpf(1)
        if atom in (3,7,8):
            lim=mp.mpf(700 if atom==3 else 40)
            clipped=bool(abs(u)>lim);clip_count+=int(clipped)
            if guarded and clipped:u=max(-lim,min(lim,u));scale=mp.mpf(0)
        if atom==0:
            deg=int(np.rint(float(p[j])));v=z**deg
            d=mp.mpf(0) if deg==0 else deg*z**(deg-1)
        elif atom==1:v=mp.sin(u+p2);d=p1*mp.cos(u+p2)
        elif atom==2:v=mp.cos(u+p2);d=-p1*mp.sin(u+p2)
        elif atom==3:v=mp.exp(u);d=p1*v*scale
        elif atom==4:
            if 1+u<=0:raise ValueError('log1p domain')
            v=mp.log1p(u);d=p1/(1+u)
        elif atom==5:
            den=1+u
            if den==0:raise ValueError('inverse-linear pole')
            v=1/den;d=-p1/den**2
        elif atom==6:
            den=1+p1*z*z
            if den==0:raise ValueError('inverse-quadratic pole')
            v=1/den;d=-2*p1*z/den**2
        elif atom==7:v=mp.sinh(u);d=p1*mp.cosh(u)*scale
        elif atom==8:v=mp.cosh(u);d=p1*mp.sinh(u)*scale
        elif atom==9:v=mp.atan(u);d=p1/(1+u*u)
        elif atom==10:
            if 1+u<0:raise ValueError('sqrt domain')
            v=mp.sqrt(1+u);d=p1/(2*v) if v!=0 else mp.inf
        else:raise ValueError(f'Unsupported atom {atom}')
        tv.append(cj*v);dv.append(cj*d*aa)
    f=mp.fsum(tv);df=mp.fsum(dv);s=mp.fsum(abs(v) for v in tv)
    eta=abs(f)/s if s else (mp.mpf(0) if f==0 else mp.inf)
    xi=abs(f)/(abs(df)*max(1,abs(x))) if df and mp.isfinite(df) else mp.inf
    return dict(f=f,residual=abs(f),df=df,scale=s,eta=eta,xi=xi,clipped_terms=clip_count)


def evaluate_mp(row,x,dps=120,guarded=False):
    with mp.workdps(dps):return _evaluate(row,x,guarded)


def mstr(v):
    if isinstance(v,(bool,int)):return v
    if v is None:return None
    return mp.nstr(v,65)


def audit_point(row,x,float_residual,float_success,tol,lo,hi):
    out={'x_float64_hex':float(x).hex(),'float64_residual':float(float_residual),
         'float64_abs_gate':bool(float_success),'tol':float(tol),'hp_low_dps':80,'hp_high_dps':120}
    results={}
    for name,guarded in (('guarded',True),('mathematical',False)):
        try:
            a=evaluate_mp(row,x,80,guarded);b=evaluate_mp(row,x,120,guarded)
            with mp.workdps(140):
                # Consistency at two finite precisions, not proof of correctness.
                denom=max(mp.mpf(1),b['scale'])
                diff=abs(a['f']-b['f'])/denom
                inside=math.isfinite(float(x)) and float(lo)<=float(x)<=float(hi)
                gate=inside and bool(b['residual']<=exact(tol))
                gate_low=inside and bool(a['residual']<=exact(tol))
                out.update({name+'_status':'ok',name+'_residual_80':mstr(a['residual']),
                    name+'_residual_120':mstr(b['residual']),name+'_termwise_eta_120':mstr(b['eta']),
                    name+'_term_scale_120':mstr(b['scale']),name+'_df_120':mstr(b['df']),
                    name+'_local_correction_proxy_120':mstr(b['xi']),
                    name+'_precision_scaled_difference':mstr(diff),name+'_precision_agreement':bool(diff<=mp.mpf('1e-50')),
                    name+'_gate_agrees_80_120':gate==gate_low,name+'_abs_gate_120':gate,
                    name+'_normalized_gate_120':inside and bool(b['eta']<=exact(tol)),
                    name+'_abs_gate_matches_float64':gate==bool(float_success)})
                results[name]=b
        except (ValueError,ZeroDivisionError,OverflowError,ArithmeticError) as e:
            out.update({name+'_status':type(e).__name__+': '+str(e),name+'_abs_gate_120':False,
                        name+'_precision_agreement':False,name+'_gate_agrees_80_120':False})
    if 'guarded' in results:
        with mp.workdps(140):
            b=results['guarded'];out['float64_guarded_scaled_discrepancy']=mstr(abs(exact(float_residual)-b['residual'])/max(1,b['scale']))
            out['guard_saturation_count']=int(b['clipped_terms'])
            out['float64_pass_but_guarded_hp_fail']=bool(float_success) and not out['guarded_abs_gate_120']
    out['float64_pass_but_mathematical_hp_fail']=bool(float_success) and not out.get('mathematical_abs_gate_120',False)
    if all(k in results for k in ('guarded','mathematical')):
        with mp.workdps(140):out['guarded_vs_mathematical_residual_difference']=mstr(abs(results['guarded']['residual']-results['mathematical']['residual']))
    out['precision_check_is_not_a_rigorous_certificate']=True
    return out


def polish_label(row,label,lo,hi):
    """Offline Newton from a stored label. This must NEVER update solver metrics.

    No complete root enumeration or proof of existence/nonexistence is claimed.
    Also check rounding to float64 and adjacent representable coordinates.
    """
    with mp.workdps(120):
        x=exact(label);l,h=exact(lo),exact(hi)
        if not mp.isfinite(x) or not l<=x<=h:return {'status':'stored_label_invalid_or_outside_domain'}
        initial=_evaluate(row,x,False);bestx=x;bestr=initial['residual'];status='diagnostic_iteration_limit'
        steps=0
        for steps in range(61):
            r=_evaluate(row,x,False)
            if r['residual']<=mp.mpf('1e-50'):
                status='diagnostic_root_found';bestx=x;bestr=r['residual'];break
            if not mp.isfinite(r['df']) or r['df']==0:status='diagnostic_derivative_unusable';break
            step=r['f']/r['df'];ok=False
            for _ in range(24):
                xx=x-step
                if l<=xx<=h:
                    try:rr=_evaluate(row,xx,False)
                    except (ValueError,ZeroDivisionError,OverflowError):rr=None
                    if rr is not None and rr['residual']<r['residual']:
                        x=xx;ok=True
                        if rr['residual']<bestr:bestx=x;bestr=rr['residual']
                        break
                step/=2
            if not ok:status='diagnostic_no_descent';break
        out={'status':status,'diagnostic_steps':steps,'stored_label_hp_residual':mstr(initial['residual']),
             'polished_root':mp.nstr(bestx,105),'polished_residual':mstr(bestr),
             'root_label_used_offline_only':True,'original_success_never_modified':True}
        if status=='diagnostic_root_found':
            rounded=float(bestx);xs=[np.nextafter(rounded,-np.inf),rounded,np.nextafter(rounded,np.inf)]
            vals=[]
            for y in xs:
                if lo<=y<=hi:
                    try:vals.append((y,_evaluate(row,y,False)['residual']))
                    except (ValueError,ZeroDivisionError,OverflowError):pass
            if vals:
                y,rmin=min(vals,key=lambda t:t[1]);out.update(neighbor_float64_best_x=float(y),
                    neighbor_float64_best_x_hex=float(y).hex(),neighbor_float64_best_hp_residual=mstr(rmin),
                    neighbor_float64_abs_gate_1e10=bool(rmin<=exact(1e-10)),
                    neighborhood_test_is_not_global_representability_proof=True)
        return out
