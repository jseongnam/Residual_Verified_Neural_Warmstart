"""Shared I/O, hashing, tokenization, checkpoint loading and legacy runtime."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CORE = ROOT / 'vendor' / 'core_sources'
sys.path.insert(0, str(CORE))
import train_global_interval_program as original
sys.path.insert(0, str(ROOT / 'vendor'))
import matched_core as matched

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

def code_hash():
    return digest({str(p.relative_to(ROOT)): sha_file(p) for p in sorted(ROOT.rglob('*.py'))
                   if not any(x in p.parts for x in ('runs', '__pycache__'))})

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str))
    os.replace(tmp, path)

def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

def load_torch(path):
    # Only local author-owned checkpoints; compatible with PyTorch 2.2 and 2.6+.
    return torch.load(path, map_location='cpu', weights_only=False)

def device_of(name):
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable. Use --device cpu for smoke tests.')
    return torch.device(name)

def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)

def environment():
    import scipy
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                scipy=scipy.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch_threads=torch.get_num_threads())

def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_runtime = None
def runtime():
    global _runtime
    if _runtime is None:
        os.environ.update(PROJECT_ROOT=str(ROOT / 'vendor'),
                          BASE_EVALUATOR=str(CORE / 'evaluate_global_local_pipeline.py'),
                          EXPRESSION_RUNTIME=str(CORE / 'expression_program.py'),
                          COMPLEX_RUNTIME=str(CORE / 'complex_equation_runtime.py'))
        ev = import_file(CORE / 'evaluate_program_global_local_pipeline.py', 'r21_program_evaluator')
        bm = import_file(CORE / 'benchmark_classical_root_baselines.py', 'r21_numerical_solver')
        _runtime = ev, bm
    return _runtime

def reject_gauge(directory, files):
    if (Path(directory) / 'gauge_manifest.json').exists():
        raise ValueError('Gauge-transformed input is outside this R2-1 experiment.')
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            for suffix in ('a', 'b'):
                key = 'model_affine_' + suffix
                if key in z and not np.array_equal(z[key], z['affine_' + suffix]):
                    raise ValueError(f'{path}: model and numerical affine fields differ.')

def load_eval(directory, limit=0):
    ev, _ = runtime()
    files = ev.discover_test_shards(str(Path(directory).resolve()))
    reject_gauge(directory, files)
    data = ev.load_test_data(files, max_samples=limit)
    if not len(data['equation_id']): raise ValueError('Empty evaluation split.')
    return data, files

def token_arrays(data, max_nodes):
    n = len(data['program_node_count'])
    if np.any(data['program_node_count'] > max_nodes):
        raise ValueError('Active program exceeds checkpoint width; no truncation is allowed.')
    ops = np.zeros((n, max_nodes), dtype=np.int64)
    vals = np.zeros((n, max_nodes), dtype=np.float32)
    width = min(max_nodes, data['program_op'].shape[1])
    ops[:, :width] = data['program_op'][:, :width]
    vals[:, :width] = data['program_value'][:, :width]
    return original.tokenize_program_batch(ops, vals, data['program_node_count'],
                                            data['affine_a'], data['affine_b'])

def make_model(cfg):
    from models import LightweightModel
    if cfg['model'] == 'transformer':
        return original.GlobalIntervalModel('transformer', cfg['top_k'], cfg['num_ops'],
                                            cfg['max_len'], cfg.get('d_model', 160))
    return LightweightModel(cfg)

@torch.no_grad()
def fast_batch_metrics(pred_z,logits,nearest_z,target_centers,target_mask,nearest_center,center_scale,max_decode_center):
    """Original metric semantics; transfer arrays once, avoiding per-row GPU sync."""
    centers=original.z_to_center_torch(pred_z,center_scale,max_decode_center).cpu().numpy()
    order=logits.argsort(dim=1,descending=True).cpu().numpy()
    nearest=original.z_to_center_torch(nearest_z,center_scale,max_decode_center).cpu().numpy()
    targets=target_centers.cpu().numpy();masks=target_mask.cpu().numpy();nt=nearest_center.cpu().numpy()
    hits={1:0,3:0,5:0,10:0,25:0};target_hits=0;target_total=0;distance=0.
    for i in range(len(centers)):
        seen=set();pred=[]
        for j in order[i]:
            c=int(centers[i,j])
            if c not in seen:seen.add(c);pred.append(c)
        true=set(map(int,targets[i][masks[i]]))
        for k in hits:hits[k]+=bool(true.intersection(pred[:k]))
        target_hits+=len(true.intersection(pred[:25]));target_total+=len(true)
        if pred and true:distance+=min(abs(x-y) for x in pred[:25] for y in true)
    n=len(centers);den=max(1,n)
    return dict(top1_hit=hits[1]/den,top3_hit=hits[3]/den,top5_hit=hits[5]/den,
         top10_hit=hits[10]/den,top25_hit=hits[25]/den,target_recall25=target_hits/max(1,target_total),
         mean_min_center_distance=distance/den,nearest_interval_hit=float(np.sum(nearest==nt))/den,
         nearest_center_mae=float(np.abs(nearest-nt).sum())/den,n=n)

def load_model(path, device):
    ck = load_torch(path)
    if ck.get('schema') == 'r21_models_v1':
        cfg = ck['model_config']
    elif ck.get('schema') == 'global_interval_program_v1':
        a = ck['args']; a = vars(a) if not isinstance(a, dict) else a
        if a['model'] != 'transformer' or a.get('mask_affine', False):
            raise ValueError('Legacy import accepts full-input Transformer checkpoints only.')
        cfg = dict(model='transformer', top_k=a.get('top_k', 25), d_model=a.get('d_model',160),
                   num_ops=a.get('num_ops',22), max_len=a.get('max_len',99),
                   max_nodes=a.get('max_nodes',96), center_scale=a.get('center_scale',8.0),
                   max_decode_center=a.get('max_decode_center',64.0))
    else: raise ValueError(f'Unsupported checkpoint schema in {path}')
    m = make_model(cfg); m.load_state_dict(ck['model_state'], strict=True)
    return m.to(device).eval(), cfg

@torch.no_grad()
def predict(model, cfg, data, device, batch_size):
    result = []
    n = len(data['equation_id'])
    # The allow-list deliberately excludes roots, targets, template IDs and bounds.
    for start in range(0, n, batch_size):
        part = {k: np.asarray(data[k])[start:start+batch_size] for k in
                ('program_op','program_value','program_node_count','affine_a','affine_b')}
        arrays = token_arrays(part, cfg['max_nodes'])
        if arrays[1].max() >= cfg['num_ops']: raise ValueError('Operator vocabulary mismatch.')
        roles, ops, nums, mask = [torch.from_numpy(a).to(device) for a in arrays]
        z, logits, _ = model(roles, ops, nums, mask)
        if not (torch.isfinite(z).all() and torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite model output; refusing a hidden midpoint fallback.')
        top = logits.argmax(1, keepdim=True)
        zz = z.gather(1, top).squeeze(1).float()
        c = original.z_to_center_torch(zz, cfg.get('center_scale',8.0), cfg.get('max_decode_center',64.0))
        result.append(c.cpu().numpy().astype(np.float64))
    return np.concatenate(result)
