"""R48 source-0 additive atom diagnostics, separate from the solver.

f(x) = b + sum c_j phi_j(a*x+d). The reported termwise normalized residual
is |f| / (|b| + sum |c_j phi_j|). At exact arithmetic, this is the minimal
componentwise relative perturbation of the independent OUTER coefficients
[b,c_1,...] with all inner/affine parameters fixed. It is NOT a backward error
with respect to constrained physical parameters, and it is NOT forward error.

The legacy float64 runtime clips exp arguments to +/-700 and sinh/cosh to
+/-40. Those guards are mirrored and flagged, not silently removed. A second,
unclipped, high-precision mathematical interpretation is audited separately.
"""
from __future__ import annotations
import math
import numpy as np
from common5 import require

ATOM_NAMES=('poly','sin','cos','exp','log1p','inv_linear','inv_quad','sinh','cosh','atan','sqrt1p')

def validate_additive(spec):
    n=len(spec['equation_id'])
    require(np.all(np.asarray(spec.get('program_source_kind',np.zeros(n)))==0),
            'Stage5 atom audit supports ONLY the observed source_kind=0 R48 corpus. Refusing a complex/native proxy substitution.')
    for k in ('bias','n_terms','atom_type','atom_coef','atom_p1','atom_p2','affine_a','affine_b'):
        require(k in spec,f'Equation definition field missing: {k}')
    nt=np.asarray(spec['n_terms']);ty=np.asarray(spec['atom_type'])
    require(ty.ndim==2 and np.all((nt>=0)&(nt<=ty.shape[1])),'Invalid active-term count')
    active=np.arange(ty.shape[1])[None,:]<nt[:,None]
    require(np.all((ty[active]>=0)&(ty[active]<11)),'Unsupported active atom')
    for k in ('bias','affine_a','affine_b'):
        require(np.isfinite(spec[k]).all(),f'Nonfinite defining coefficient {k}')
    for k in ('atom_coef','atom_p1','atom_p2'):
        require(np.asarray(spec[k]).shape==ty.shape and np.isfinite(np.asarray(spec[k])[active]).all(),f'Invalid {k}')


def terms64(spec,x):
    """Same atom formulas, term order and guards as the supplied base runtime."""
    x=np.asarray(x,dtype=np.float64).reshape(-1);n=len(x)
    z=np.asarray(spec['affine_a'],np.float64)*x+np.asarray(spec['affine_b'],np.float64)
    ty=np.asarray(spec['atom_type']);nt=np.asarray(spec['n_terms']);m=ty.shape[1]
    terms=np.zeros((n,m+1),np.float64);terms[:,0]=spec['bias']
    clipped=np.zeros(n,np.int32);pole=np.full(n,np.inf);invalid=np.zeros(n,bool)
    f=np.asarray(spec['bias'],np.float64).copy()
    with np.errstate(all='ignore'):
        for j in range(m):
            for atom in range(11):
                rows=(nt>j)&(ty[:,j]==atom)
                if not rows.any():continue
                zz=z[rows];c=np.asarray(spec['atom_coef'],np.float64)[rows,j]
                p=np.asarray(spec['atom_p1'],np.float64)[rows,j];q=np.asarray(spec['atom_p2'],np.float64)[rows,j]
                t=p*zz
                if atom==0: v=zz**np.rint(p).astype(np.int64)
                elif atom==1:v=np.sin(t+q)
                elif atom==2:v=np.cos(t+q)
                elif atom==3:
                    clipped[rows]+=(np.abs(t)>700);v=np.exp(np.clip(t,-700.,700.))
                elif atom==4:
                    invalid[rows]|=(1+t)<=0;v=np.log1p(t)
                elif atom==5:
                    den=1+t;pole[rows]=np.minimum(pole[rows],np.abs(den));invalid[rows]|=(den==0);v=1./den
                elif atom==6:
                    den=1.+p*zz*zz;pole[rows]=np.minimum(pole[rows],np.abs(den));invalid[rows]|=(den==0);v=1./den
                elif atom==7:
                    clipped[rows]+=(np.abs(t)>40);v=np.sinh(np.clip(t,-40.,40.))
                elif atom==8:
                    clipped[rows]+=(np.abs(t)>40);v=np.cosh(np.clip(t,-40.,40.))
                elif atom==9:v=np.arctan(t)
                else:
                    invalid[rows]|=(1+t)<0;v=np.sqrt(1.+t)
                terms[rows,j+1]=c*v;f[rows]+=c*v
    return terms,f,clipped,pole,invalid


def normalize_residual(residual,terms):
    """Use scaling to avoid overflow in sum(abs(terms)); no arbitrary +1 floor."""
    r=np.asarray(residual,dtype=np.float64);t=np.abs(np.asarray(terms,dtype=np.float64))
    valid=np.isfinite(r)&np.isfinite(t).all(axis=1)
    top=np.max(t,axis=1);positive=valid&(top>0)
    eta=np.full(len(r),np.inf);logscale=np.full(len(r),np.nan);scale=np.full(len(r),np.inf)
    zero=valid&(top==0);eta[zero&(r==0)]=0.;scale[zero]=0.;logscale[zero]=-np.inf
    with np.errstate(all='ignore'):
        s=np.sum(t[positive]/top[positive,None],axis=1)
        eta[positive]=(r[positive]/top[positive])/s
        logscale[positive]=np.log10(top[positive])+np.log10(s)
        scale[positive]=top[positive]*s
    known=valid&((top>0)|((top==0)&(r==0)))&np.isfinite(eta)
    eta[~known]=np.inf
    return eta,known,scale,logscale


def diagnostics(spec,x,residual,success,tol,lo,hi,ev):
    """Analysis-only term decomposition and derivative call; NOT charged as online work.

    The solver already supplied original residual. No additional f call is made.
    A separately reconstructed term sum is checked in units of its term scale,
    since vectorized transcendental calls may differ by a few rounding bits.
    """
    terms,f,clips,pole,invalid=terms64(spec,x)
    eta,known,scale,logscale=normalize_residual(residual,terms)
    # Control for implementation drift, scaled by term magnitudes rather than
    # near-zero cancellation-prone f. True high precision checking follows later.
    diff=np.abs(np.abs(f)-np.asarray(residual));ratio,ok,_,_=normalize_residual(diff,terms)
    finite=np.isfinite(f)&np.isfinite(residual)
    require(np.all(~finite | (ratio<=128*np.finfo(float).eps)),
            'Atom reconstruction and frozen runtime disagree beyond rounding. Stop before interpreting normalized errors.')
    with np.errstate(all='ignore'):
        df=np.asarray(ev.evaluate_derivative(spec,np.asarray(x,np.float64)),np.float64)
        xi=np.abs(np.asarray(residual))/np.abs(df)/np.maximum(1.,np.abs(x))
    xi_known=np.isfinite(x)&np.isfinite(residual)&np.isfinite(df)&(df!=0)&np.isfinite(xi)
    xi[~xi_known]=np.inf
    inside=np.isfinite(x)&(x>=lo)&(x<=hi)
    eta_pass=inside&known&(~invalid)&(eta<=tol)
    # Mixed absolute/relative bias-only scaling is supplementary, not invariant
    # under all equation rescalings and not a physical-parameter certificate.
    with np.errstate(all='ignore'):
        bias_eta=np.asarray(residual)/np.maximum(1.,np.abs(spec['bias']))
    return dict(termwise_normalized_residual=eta,normalized_available=known,
        term_scale=scale,log10_term_scale=logscale,normalized_diagnostic_pass=eta_pass,
        absolute_pass_normalized_fail=np.asarray(success,bool)&~eta_pass,
        absolute_fail_normalized_pass=~np.asarray(success,bool)&eta_pass,
        final_clipped_atom_count=clips,final_atom_domain_invalid=invalid,
        min_abs_rational_denominator=pole,derivative_at_final=df,
        local_newton_correction_proxy=xi,correction_proxy_available=xi_known,
        bias_scaled_residual=bias_eta,term_reconstruction_scaled_difference=ratio,
        diagnostic_term_decompositions=np.ones(len(x),np.int64),
        diagnostic_derivative_requests=np.ones(len(x),np.int64))
