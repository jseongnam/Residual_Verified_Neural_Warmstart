"""Uninstrumented production-style timing path; exact source solver is imported.
The lightweight orchestration is checked against the prior counted engine before
any timing result is accepted. No cached centers/tokens/roots inside service().
"""
from __future__ import annotations
import math, time
import numpy as np
import torch
from matched_core import OFFSETS9, offsets10, accepted, safe_abs, numerical_spec, valid_bounds, subset
from common6 import require, METHODS


def raw_equations(spec):
    """Stage6 input boundary: dtype-normalized CPU equation arrays, no labels.
    The 28-template R48 in this study is additive-dispatch source=0. Refuse a
    different corpus rather than pretending a generic parser was implemented.
    """
    require(np.all(np.asarray(spec['program_source_kind'])==0),
            'Stage6 currently binds additive-dispatch R48 only. Do not silently change benchmark.')
    return {k:np.asarray(v) for k,v in numerical_spec(spec).items()
            if k not in ('program_op','program_value','program_node_count')}


def encode_equations(ev,raw):
    """Same source helpers as load_test_data, but no root/target labels or file IO.
    No f or f-prime queries: symbolic/parameter encoding, charged in neural time.
    """
    n=len(raw['equation_id']);width=int(ev.expr.MAX_PROGRAM_NODES)
    op=np.zeros((n,width),np.uint8);val=np.zeros((n,width),np.float32);cnt=np.zeros(n,np.uint8)
    for i in range(n):
        node=ev.additive_row_to_node(float(raw['bias'][i]),int(raw['n_terms'][i]),raw['atom_type'][i],
            raw['atom_coef'][i],raw['atom_p1'][i],raw['atom_p2'][i])
        op[i],val[i],cnt[i]=ev.encode_node(node,width)
    return {**raw,'program_op':op,'program_value':val,'program_node_count':cnt}


class ResidentGlobal:
    """Load once; invoke the same tokenizer, network, decoder and ranking helpers.
    no_grad/autocast semantics match original predict_intervals. No compile,
    CUDA graph, tensor cache, precision change, or data-dependent model choice.
    """
    def __init__(self,ev,trainer,checkpoint,device):
        self.ev=ev;self.tr=trainer;self.device=torch.device(device)
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False) # trusted own checkpoint only
        require(ck.get('schema')=='global_interval_program_v1','Wrong checkpoint schema')
        a=ck.get('args',{});get=lambda k,d:ev.object_value(a,k,d)
        self.backbone=str(get('model','transformer'));self.k=int(get('top_k',25))
        self.scale=float(get('center_scale',8.));self.maximum=float(get('max_decode_center',64.))
        self.nodes=int(get('max_nodes',ev.expr.MAX_PROGRAM_NODES));length=int(get('max_len',self.nodes+3))
        require(self.k==25,'Expected unchanged 25-query training architecture')
        self.model=trainer.GlobalIntervalModel(self.backbone,self.k,int(get('num_ops',ev.expr.NUM_OPS)),length,int(get('d_model',160))).to(self.device)
        self.model.load_state_dict(ck['model_state'],strict=True);self.model.eval()
        self.amp_enabled=self.device.type=='cuda'
        self.amp_dtype=torch.bfloat16 if self.amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
        self.sync()

    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def predict(self,raw,batch_size,profile=None):
        def mark(name,t):
            if profile is not None:profile[name]=profile.get(name,0.0)+(time.perf_counter()-t)
        t=time.perf_counter() if profile is not None else 0.
        data=encode_equations(self.ev,raw)
        op,val,cnt=self.ev.adapt_program_width(np.asarray(data['program_op']),np.asarray(data['program_value']),np.asarray(data['program_node_count']),self.nodes)
        aa=np.asarray(data['affine_a'],np.float32);bb=np.asarray(data['affine_b'],np.float32)
        mark('symbolic_encoding_seconds',t)
        n=len(aa);out=np.zeros((n,1),np.int64)
        for start in range(0,n,batch_size):
            stop=min(start+batch_size,n)
            t=time.perf_counter() if profile is not None else 0.
            tokens=self.tr.tokenize_program_batch(op[start:stop],val[start:stop],cnt[start:stop],aa[start:stop],bb[start:stop])
            mark('cpu_tokenization_seconds',t)
            if profile is not None:self.sync()
            t=time.perf_counter() if profile is not None else 0.
            roles,ops,nums,mask=[torch.from_numpy(v).to(self.device,non_blocking=True) for v in tokens]
            if profile is not None:self.sync()
            mark('host_to_device_seconds',t)
            t=time.perf_counter() if profile is not None else 0.
            with torch.autocast(device_type=self.device.type,dtype=self.amp_dtype,enabled=self.amp_enabled):
                pred_z,logits,near=self.model(roles,ops,nums,mask)
            if profile is not None:self.sync()
            mark('network_forward_seconds',t)
            t=time.perf_counter() if profile is not None else 0.
            decoded=self.tr.z_to_center_torch(pred_z,self.scale,self.maximum).to(torch.int64)
            nearest=self.tr.z_to_center_torch(near,self.scale,self.maximum).to(torch.int64)
            decoded_np=decoded.detach().cpu().numpy();logits_np=logits.detach().float().cpu().numpy();nearest_np=nearest.detach().cpu().numpy()
            if profile is not None:self.sync()
            mark('decode_device_to_host_seconds',t)
            t=time.perf_counter() if profile is not None else 0.
            for j in range(stop-start):
                out[start+j]=self.ev._filled_candidates(decoded_np[j],logits_np[j],int(nearest_np[j]),1,int(round(self.maximum)))
            mark('cpu_candidate_ranking_seconds',t)
        return out[:,0].astype(np.float64)


class PlainRow:
    # No f/df counters and no SHA256/ownership checks in timed region.
    def __init__(self,ev,spec):self.ev=ev;self.spec=spec
    def f(self,x):return float(self.ev.evaluate_equation(self.spec,np.asarray([x],np.float64))[0])
    def df(self,x):return float(self.ev.evaluate_derivative(self.spec,np.asarray([x],np.float64))[0])


def seeds_for(method,ev,spec,lo,hi,center=None):
    mid=.5*(lo+hi)
    if method=='global_b10':return offsets10(float(center),mid)
    if method=='midpoint_b1':return np.asarray([mid])
    if method=='midpoint_b10':return offsets10(mid,mid)
    if method=='uniform_s10':
        s=np.linspace(lo,hi,10,dtype=np.float64)
        return s[np.argsort(np.abs(s-mid),kind='stable')]
    if method=='grid_ranked_g129_b10':
        s=np.linspace(lo,hi,129,dtype=np.float64)
        try:y=ev.evaluate_equation(spec,s[None,:])[0]
        except Exception:y=np.full(129,np.inf)
        score=safe_abs(y)
        return np.full(10,mid) if not np.isfinite(score).any() else s[np.argsort(score,kind='stable')[:10]]
    raise ValueError(method)


def plain_ladder(ev,solver,row,seeds,lo,hi,tol,maxiter):
    fn=PlainRow(ev,row);best_x=float(np.clip(seeds[0],lo,hi));best_r=np.inf;iters=0;attempts=0
    for j,z in enumerate(seeds,1):
        if not np.isfinite(z):z=(lo+hi)/2
        x,r,it=solver(fn,float(np.clip(z,lo,hi)),lo,hi,float(tol),int(maxiter))
        r=float(r) if math.isfinite(float(r)) else np.inf
        if r<best_r:best_x,best_r=float(x),r
        iters+=int(it);attempts=j
        if bool(accepted(best_x,best_r,lo,hi,tol)):break
    try:res=float(safe_abs(ev.evaluate_equation(row,np.asarray([best_x])))[0])
    except Exception:res=np.inf
    return best_x,best_r,res,bool(accepted(best_x,res,lo,hi,tol)),attempts,iters


def solve_batch(ev,solver,raw,method,centers,policy):
    lo,hi=valid_bounds(raw,*policy['domain']);n=len(lo)
    x=np.empty(n);sr=np.empty(n);r=np.empty(n);ok=np.empty(n,bool);att=np.empty(n,np.int16);it=np.empty(n,np.int32)
    for i in range(n):
        row=subset(raw,np.array([i],np.int64))
        seeds=seeds_for(method,ev,row,float(lo[i]),float(hi[i]),None if centers is None else centers[i])
        x[i],sr[i],r[i],ok[i],att[i],it[i]=plain_ladder(ev,solver,row,seeds,float(lo[i]),float(hi[i]),policy['tol'],policy['maxiter'])
    return {'equation_id':raw['equation_id'],'x_final':x,'solver_residual':sr,'residual':r,'success':ok,'attempts':att,'iterations_solver_reported':it}


def service(ev,solver,model,raw,method,policy,inference_batch,profile=None):
    # Full in-memory request -> final host results. No reference archive lookup.
    c=model.predict(raw,inference_batch,profile) if method=='global_b10' else None
    t=time.perf_counter() if profile is not None else 0.
    result=solve_batch(ev,solver,raw,method,c,policy)
    if profile is not None:profile['newton_rescue_final_gate_seconds']=time.perf_counter()-t
    if c is not None:result['global_center']=c
    return result
