"""Stage 4 integrity, file binding and pure statistics helpers.

The sole new scientific factor is the global neural training seed.
"""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
from types import SimpleNamespace
import numpy as np
from matched_core import (IntegrityError, array_hash, sha_file, write_csv, write_json,
                          json_safe, wilson)

SEEDS = [1234, 2026, 3407, 7777, 10001]
DRAWS = [0, 1, 2]
TRAINER_SHA = '03054dc279a19750dbdd03a34f7fff08ca4c9921e7eebca0786b29035e2b646c'
HYPER_KEYS = ('model', 'top_k', 'center_scale', 'max_decode_center', 'd_model',
              'batch_size', 'num_workers', 'epochs', 'patience', 'lr',
              'weight_decay', 'grad_clip', 'no_amp', 'max_nodes', 'num_ops', 'max_len')
REQUIRED = {'program_op','program_value','program_node_count','affine_a','affine_b',
            'target_centers','target_mask','nearest_center'}
PACKAGE_ROOT = Path(__file__).parent
PACKAGE_CODE = ('stage4_common.py','prepare_stage4.py','train_stage4.py','evaluate_stage4.py',
                'report_stage4.py','run_stage4.py','matched_core.py','stage3_inputs.py')


def require(ok, message):
    if not ok:
        raise IntegrityError(message)


def read_json(p):
    p = Path(p)
    if not p.is_file():
        raise FileNotFoundError(f'Required file missing: {p}')
    return json.loads(p.read_text(encoding='utf-8'))


def digest_json(obj):
    return hashlib.sha256(json.dumps(json_safe(obj), sort_keys=True, separators=(',',':'),
                                    allow_nan=False).encode()).hexdigest()


def file_record(p):
    p = Path(p).expanduser().absolute()
    require(p.is_file(), f'Missing input: {p}')
    return {'path':str(p), 'sha256':sha_file(p), 'bytes':p.stat().st_size}


def check_record(rec):
    require(sha_file(Path(rec['path'])) == rec['sha256'], f'Changed input: {rec["path"]}')


@contextlib.contextmanager
def lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise IntegrityError(f'Another job owns lock: {path}')
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def environment():
    import torch
    versions = {}
    for name in ('torch','numpy','scipy','pandas'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    return {'python':sys.version, 'python_executable':sys.executable,
            'platform':platform.platform(), 'versions':versions,
            'torch_cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'threads':{x:os.environ.get(x) for x in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
            'torch_flags':{'matmul_precision':torch.get_float32_matmul_precision(),
                'cudnn_benchmark':torch.backends.cudnn.benchmark,
                'cudnn_deterministic':torch.backends.cudnn.deterministic,
                'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()},
            'historical_training_environment_proven':False}


def env_key(e):
    return {k:e[k] for k in ('python','versions','torch_cuda','gpu','threads','torch_flags')}


def load_protocol(root, check_sources=True):
    root = Path(root)
    p = read_json(root/'protocol.json')
    body = dict(p); supplied = body.pop('protocol_sha256')
    require(digest_json(body) == supplied, 'protocol.json was edited after inspect; use a separate experiment directory.')
    require(p['train_seeds']==SEEDS and p['draws']==DRAWS, 'Unexpected cohort plan.')
    require(p['policy']['selected_budget']==10, 'This package is bound to the existing B=10 policy.')
    if check_sources:
        for rec in p['sources'].values(): check_record(rec)
        for rec in p['package_code'].values(): check_record(rec)
        for rec in (p['frozen_policy_record'],p['stage2_manifest_record'],p['generation_manifest_record']):
            check_record(rec)
    return p


def original_trainer(p):
    # Import with a real module name so Python 3.14 spawn/forkserver DataLoader
    # workers can import the dataset class. Not an unimportable dynamic alias.
    source = Path(p['sources']['trainer']['path'])
    parent = str(source.parent)
    if parent not in sys.path: sys.path.insert(0,parent)
    m = importlib.import_module(source.stem)
    require(Path(m.__file__).resolve()==source.resolve(), 'Wrong training module imported.')
    return m


def args_for_seed(p, seed, run_dir):
    a = dict(p['hyperparameters'])
    a.update(data_dir=p['training_data_dir'], out_dir=str(run_dir),seed=int(seed),
             run_test=False,test_only=False,checkpoint=None)
    return SimpleNamespace(**a)


def state_hash(state):
    import torch
    h = hashlib.sha256()
    for k in sorted(state):
        t=state[k].detach().cpu().contiguous()
        h.update(k.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        # Byte view works for BF16 as well as FP32 without a NumPy BF16 dtype.
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def capture_rng():
    import torch
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'torch_cpu':torch.get_rng_state(),
            'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(r):
    import torch
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch_cpu'])
    if r['torch_cuda'] is not None:
        require(torch.cuda.is_available(), 'CUDA RNG checkpoint cannot resume on CPU.')
        torch.cuda.set_rng_state_all(r['torch_cuda'])


def validation_score(v):
    # Exactly the source trainer's rule, not new test/rescue-driven selection.
    return float(v['top5_hit']) + .25*float(v['target_recall25']) - 1e-4*float(v['mean_min_center_distance'])


def model_input_fingerprints(arrays):
    """Canonical ACTIVE prefix program + affine inputs, not IDs or root labels.
    Exact input duplicates are detected; symbolic equivalence is not certified.
    Each NPZ member must already be loaded once before calling this function.
    """
    ops=np.asarray(arrays['program_op']); vals=np.asarray(arrays['program_value'],dtype='<f4')
    count=np.asarray(arrays['program_node_count'],dtype=np.int64)
    aff=np.stack([arrays['affine_a'],arrays['affine_b']],axis=-1).astype('<f4')
    require(ops.shape==vals.shape and ops.ndim==2 and len(count)==len(ops),'Bad program arrays')
    result=[]
    for i,n in enumerate(count):
        n=int(n);require(0<n<=ops.shape[1], 'Invalid node count')
        require(np.isfinite(vals[i,:n]).all() and np.isfinite(aff[i]).all(),'Nonfinite active model input')
        vv=vals[i,:n].copy(); vv[vv==0]=0  # canonical signed zero
        aa=aff[i].copy();aa[aa==0]=0
        h=hashlib.sha256()
        h.update(n.to_bytes(4,'little'));h.update(np.asarray(ops[i,:n],dtype='<i8').tobytes())
        h.update(vv.tobytes());h.update(aa.tobytes());result.append(h.digest())
    return result


def read_npz(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def atomic_npz(path, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+'.tmp.npz')
    np.savez_compressed(tmp,**arrays);os.replace(tmp,path)


def configure_runtime(p):
    import torch
    f=p['environment']['torch_flags']
    torch.set_float32_matmul_precision(f['matmul_precision'])
    torch.backends.cudnn.benchmark=f['cudnn_benchmark']
    torch.backends.cudnn.deterministic=f['cudnn_deterministic']
    torch.use_deterministic_algorithms(f['deterministic_algorithms'])
    require(env_key(environment())==env_key(p['environment']),
            'Python/library/GPU/thread flags changed since inspect; do not mix training environments.')


def cpu_state(model):
    return {k:t.detach().cpu().clone() for k,t in model.state_dict().items()}


def mean_sd(x):
    a=np.asarray(x,dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if len(a)>1 else None
