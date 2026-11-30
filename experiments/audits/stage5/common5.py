"""I/O, immutable provenance, resumable output. No writes to prior stages."""
from __future__ import annotations
import contextlib, fcntl, hashlib, importlib.metadata, json, os, sys, time
from pathlib import Path
import numpy as np
from matched_core import IntegrityError, sha_file, write_json, write_csv, ids_of

SEEDS=(1234,2026,3407,7777,10001)
DRAWS=(0,1,2)
TOLS=(1e-10,1e-6,1e-8,1e-12) # reproduce the existing gate BEFORE sensitivity runs
BASELINES=('midpoint_b1','midpoint_b10','uniform_starts_s10_b10','grid_ranked_g129_b10')
COMPARE_KEYS=('x_final','residual','solver_residual','success','nf_search','nf_correction',
              'nf_verification','nf_inside_derivative','nd_requested','attempts',
              'iterations_solver_reported','nf_total_accounted')

def require(ok,message):
    if not ok: raise IntegrityError(message)

def read_json(path):
    with Path(path).open(encoding='utf-8') as f: return json.load(f)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files} # NPZ members loaded ONCE, not inside row loops

def atomic_npz(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def file_record(path):
    path=Path(path).expanduser().resolve()
    require(path.is_file(),f'Required input missing: {path}')
    return {'path':str(path),'sha256':sha_file(path),'bytes':path.stat().st_size}

def check_record(r):
    p=Path(r['path']);require(p.is_file(),f'Input missing: {p}')
    require(sha_file(p)==r['sha256'],f'Input changed since binding: {p}')

def freeze_json(path,obj):
    path=Path(path)
    if path.exists():require(read_json(path)==obj,f'Immutable record changed: {path}. Use a new output root only for an explicitly different diagnostic protocol.')
    else:write_json(path,obj)

def stamp(path):
    write_json(Path(str(path)+'.sha256.json'),{'sha256':sha_file(path)})

def verified_file(path):
    p=Path(path);r=Path(str(path)+'.sha256.json')
    if not p.exists() or not r.exists():return False
    require(sha_file(p)==read_json(r)['sha256'],f'Cached output corrupt: {p}')
    return True

@contextlib.contextmanager
def locked(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f'Another process is working on this output: {path}')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def tol_name(t):return f'tau_{t:.0e}'.replace('+','')
def job_name(unit,draw,t):return f'{unit}__draw{draw}__{tol_name(t)}'
def eq(x,y):
    x=np.asarray(x);y=np.asarray(y)
    return x.shape==y.shape and bool(np.array_equal(x,y,equal_nan=True))

def check_replay(arr,ref,indices,label):
    for k in COMPARE_KEYS:
        require(k in arr and k in ref,f'{label}: missing reference field {k}')
        require(eq(arr[k],ref[k][indices]),f'{label}: exact replay mismatch in {k}; no automatic tolerance relaxation.')

def align(arr,ids,label):
    source=ids_of(arr)
    require(len(source)==len(set(source)),f'{label}: duplicate equation IDs')
    require(len(ids)==len(set(ids)) and set(source)==set(ids),f'{label}: ID sets differ')
    lookup={s:i for i,s in enumerate(source)};order=np.asarray([lookup[s] for s in ids],np.int64)
    n=len(source)
    return {k:v[order] if v.ndim and v.shape[0]==n else v for k,v in arr.items()}

def versions():
    names=('numpy','scipy','mpmath','torch','matplotlib')
    out={}
    for x in names:
        try:out[x]=importlib.metadata.version(x)
        except importlib.metadata.PackageNotFoundError:out[x]=None
    return {'python':sys.version,'executable':sys.executable,'packages':out,
            'threads':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}}

def quantiles_with_failures(a,prefix):
    a=np.asarray(a,dtype=float);finite=np.isfinite(a);allv=np.where(finite,a,np.inf)
    d={prefix+'_nonfinite_count':int((~finite).sum()),prefix+'_max_all':float(np.max(allv))}
    for q,lab in ((.5,'p50'),(.9,'p90'),(.99,'p99')):
        d[prefix+'_'+lab+'_all']=float(np.quantile(allv,q,method='nearest'))
    d[prefix+'_median_finite']=float(np.median(a[finite])) if finite.any() else None
    return d
