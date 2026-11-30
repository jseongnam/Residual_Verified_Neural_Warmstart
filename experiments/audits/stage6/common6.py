"""Stage 6 shared IO/identities. Timing workers import this after their start stamp."""
from __future__ import annotations
import contextlib, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
from matched_core import IntegrityError, sha_file, write_json, write_csv, ids_of, subset, array_hash
from stage3_inputs import load_json, require, load_archive, matching_hash

METHODS = ['global_b10', 'midpoint_b1', 'midpoint_b10', 'uniform_s10', 'grid_ranked_g129_b10']
RESULT_KEYS = ['x_final','solver_residual','residual','success','attempts','iterations_solver_reported']

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()

def atomic_npz(path, **arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def interpreter(path=None):
    # NEVER resolve a venv python symlink.
    return os.path.abspath(os.path.expanduser(str(path or sys.executable)))

def exact(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape:return False
    if a.dtype.kind in 'fc' and b.dtype.kind in 'fc':return bool(np.array_equal(a,b,equal_nan=True))
    return bool(np.array_equal(a,b))

def compare(a,b,keys=RESULT_KEYS):
    fields={}
    for k in keys:
        require(k in a and k in b, f'Missing comparison field {k}')
        x,y=np.asarray(a[k]),np.asarray(b[k]);require(x.shape==y.shape,f'Shape mismatch: {k}')
        eq=(x==y)
        if x.dtype.kind in 'fc' and y.dtype.kind in 'fc':eq=eq|(np.isnan(x)&np.isnan(y))
        fields[k]={'equal':int(eq.sum()),'total':int(eq.size),'different':int((~eq).sum())}
    return {'all_equal':all(v['different']==0 for v in fields.values()),'fields':fields}

def assert_equal(a,b,label,keys=RESULT_KEYS):
    r=compare(a,b,keys)
    require(r['all_equal'], f'{label}: exact replay mismatch: {r}')
    return r

def align_rows(archive,target_ids,strict_sets=True):
    src=ids_of(archive);require(len(set(src))==len(src),'Duplicate source IDs')
    require(len(set(target_ids))==len(target_ids),'Duplicate target IDs')
    if strict_sets:require(set(src)==set(target_ids),'ID sets differ')
    pos={v:i for i,v in enumerate(src)}
    require(all(v in pos for v in target_ids),'Reference IDs missing')
    ii=np.array([pos[v] for v in target_ids],dtype=np.int64)
    return {k:np.asarray(v)[ii] for k,v in archive.items() if np.asarray(v).ndim and len(v)==len(src)}

def record(path):
    p=Path(path).expanduser().resolve();return {'path':str(p),'sha256':sha_file(p),'bytes':p.stat().st_size}

def validate_records(records):
    for r in records:matching_hash(Path(r['path']),r['sha256'],r['path'])

def _command(cmd):
    try:
        c=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10)
        return c.stdout.strip()
    except (OSError,subprocess.TimeoutExpired) as e:return str(e)

def telemetry():
    # No polling in the timed region. Do not kill other users' processes.
    raw=_command(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])
    other=[]
    for line in raw.splitlines():
        t=line.split(',')[0].strip()
        if t.isdigit() and int(t)!=os.getpid():other.append(line)
    return {'unix':time.time(),'pid':os.getpid(),'gpu':_command(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw','--format=csv']),
        'compute_processes':raw,'other_gpu_processes':other,'possible_gpu_contention':bool(other),
        'cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        'load_average':list(os.getloadavg()) if hasattr(os,'getloadavg') else None}

def runtime_environment(torch):
    import scipy
    return {'python':sys.version,'executable':sys.executable,'sys_prefix':sys.prefix,'sys_base_prefix':sys.base_prefix,
        'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'torch':torch.__version__,
        'torch_cuda':torch.version.cuda,'cpu_count':os.cpu_count(),'torch_threads':torch.get_num_threads(),
        'torch_interop_threads':torch.get_num_interop_threads(),'cuda_available':torch.cuda.is_available(),
        'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,
        'matmul_precision':torch.get_float32_matmul_precision(),'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
        'cudnn_benchmark':torch.backends.cudnn.benchmark,'thread_env':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']}}

@contextlib.contextmanager
def lock(path):
    import fcntl
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f'Another Stage6 process uses {p}')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def save_trial(folder,job,metrics,arrays):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    atomic_npz(folder/'outputs.npz',**arrays)
    write_json(folder/'metrics.json',metrics)
    write_json(folder/'complete.json',{'job_sha256':digest(job),'outputs_sha256':sha_file(folder/'outputs.npz'),'metrics_sha256':sha_file(folder/'metrics.json'),'status':'ok'})

def cached_trial(folder,job):
    f=Path(folder)/'complete.json'
    if not f.exists():return None
    d=load_json(f);require(d['job_sha256']==digest(job),'Resume job changed')
    for name,key in [('outputs.npz','outputs_sha256'),('metrics.json','metrics_sha256')]:matching_hash(Path(folder)/name,d[key],name)
    return load_json(Path(folder)/'metrics.json')
