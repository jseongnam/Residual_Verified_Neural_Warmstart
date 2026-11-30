#!/usr/bin/env python3
"""Create an equation-preserving random internal-coordinate gauge.

For original g(a*x+b), choose q independently and encode
    h(u)=g(u-q),  a'=a, b'=b+q.
Then h(a'*x+b') == g(a*x+b), but -b'/a' is no longer a planted center.
Numerical solving retains the original float64 additive coefficients; only the
model-facing program and affine tokens are gauge transformed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np


def import_file(path: Path, name: str):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise ImportError(path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod


def parse_node(expr, ops, values, index=0):
    op=int(ops[index]); arity=expr.OP_ARITY[op]; children=[]; cursor=index+1
    for _ in range(arity):
        child,cursor=parse_node(expr,ops,values,cursor); children.append(child)
    value=float(values[index]) if op==expr.OP_CONST else 0.0
    return expr.Node(op,value,tuple(children)),cursor


def shift_variables(expr,node,q):
    if node.op==expr.OP_VAR:
        return expr.add(expr.var(),expr.const(-q))
    return expr.Node(node.op,node.value,tuple(shift_variables(expr,c,q) for c in node.children))


def row_q(eq_id,seed,qmax):
    digest=hashlib.sha256(f"gauge:{seed}:{eq_id}".encode()).digest()
    integer=int.from_bytes(digest[:8],"little")
    return (integer/(2**64-1)*2.0-1.0)*qmax


def main():
    p=argparse.ArgumentParser(); p.add_argument("--input-dir",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--core-dir",type=Path,default=Path(__file__).parent/"core_sources"); p.add_argument("--seed",type=int,default=552901); p.add_argument("--q-max",type=float,default=24.0); p.add_argument("--overwrite",action="store_true"); a=p.parse_args()
    if a.input_dir.resolve()==a.output_dir.resolve(): p.error("input and output must differ")
    expr=import_file(a.core_dir.resolve()/"expression_program.py","gauge_expression_program")
    a.output_dir.mkdir(parents=True,exist_ok=True); records=[]
    for source in sorted(a.input_dir.glob("*_shard_*.npz")):
        target=a.output_dir/source.name
        if target.exists() and not a.overwrite: records.append({"file":str(target),"skipped":True}); continue
        with np.load(source,allow_pickle=False) as z: payload={k:np.asarray(z[k]) for k in z.files}
        if not {"program_op","program_value","program_node_count"} <= set(payload): raise RuntimeError("run convert_to_program_shards.py first")
        original_b=np.asarray(payload["affine_b"],dtype=np.float64).copy(); n=len(original_b)
        q=np.asarray([row_q(v,a.seed,a.q_max) for v in payload["equation_id"]],dtype=np.float64)
        new_op=np.zeros_like(payload["program_op"]); new_value=np.zeros_like(payload["program_value"]); new_count=np.zeros_like(payload["program_node_count"])
        for i in range(n):
            count=int(payload["program_node_count"][i]); node,end=parse_node(expr,payload["program_op"][i,:count],payload["program_value"][i,:count])
            if end!=count: raise RuntimeError(f"prefix parse mismatch row {i}")
            op,val,cnt=expr.encode_prefix(shift_variables(expr,node,float(q[i])),max_nodes=payload["program_op"].shape[1])
            new_op[i],new_value[i],new_count[i]=op,val,cnt
        payload["program_op"],payload["program_value"],payload["program_node_count"]=new_op,new_value,new_count
        payload["numerical_affine_a"]=np.asarray(payload["affine_a"],dtype=np.float64)
        payload["numerical_affine_b"]=original_b
        payload["affine_b"]=original_b+q
        payload["model_affine_a"]=np.asarray(payload["affine_a"])
        payload["model_affine_b"]=np.asarray(payload["affine_b"])
        payload["gauge_q"]=q
        temporary=target.with_suffix(".tmp.npz"); np.savez(temporary,**payload); os.replace(temporary,target)
        records.append({"file":str(target),"n":n,"q_min":float(q.min()),"q_max":float(q.max()),"max_nodes":int(new_count.max())}); print("[OK]",target.name,flush=True)
    (a.output_dir/"gauge_manifest.json").write_text(json.dumps({"schema":"rv_gc_equation_preserving_gauge_v1","identity":"h(a*x+b+q)=g(a*x+b), h(u)=g(u-q)","q_distribution":f"deterministic hash-uniform(-{a.q_max},{a.q_max})","seed":a.seed,"root_labels_recomputed":False,"physical_equation_and_roots":"unchanged","records":records},indent=2),encoding="utf-8")


if __name__=="__main__": main()
