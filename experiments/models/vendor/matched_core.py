"""Matched scalar root-solving engine. No training, no root-label use.

Every numerical solve calls the user's imported safeguarded_newton unchanged.
Nf counts public original-equation queries INCLUDING those made inside df.
Nd is a separate count of derivative requests, not an extra term to add to Nf.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import sys
from typing import Any

import numpy as np


class IntegrityError(BaseException):
    """Not swallowed by legacy numerical solvers' broad except Exception."""


def import_path(path: Path, name: str):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def normalize_id(v: Any) -> str:
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bytes):
        v = v.decode('utf-8', errors='strict')
    if isinstance(v, float):
        raise IntegrityError('Floating-point equation IDs are not accepted (possible precision loss).')
    s = str(v).strip()
    try:
        return str(int(s) % (1 << 64))
    except ValueError:
        return s


def ids_of(data) -> list[str]:
    if 'equation_id' not in data:
        raise IntegrityError('equation_id missing; no row-order guessing is allowed.')
    a = np.asarray(data['equation_id'])
    if a.ndim != 1:
        raise IntegrityError(f'equation_id must be 1D, got {a.shape}')
    return [normalize_id(v) for v in a]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def array_hash(a: Any) -> str:
    a = np.ascontiguousarray(a)
    if a.dtype.hasobject:
        raise IntegrityError('Object arrays not accepted.')
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def json_safe(x: Any):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def write_json(p: Path, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(json_safe(x), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)


def write_csv(p: Path, rows: list[dict]):
    import csv
    p.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        if columns:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader(); w.writerows(rows)
    os.replace(tmp, p)


# Explicit allow-list: no roots_all, root_nearest, target_centers or root labels.
SPEC_KEYS = (
    'equation_id', 'program_source_kind', 'equation_kind', 'bias', 'n_terms',
    'atom_type', 'atom_coef', 'atom_p1', 'atom_p2', 'affine_a', 'affine_b',
    'complex_family_id', 'complex_params', 'program_op', 'program_value',
    'program_node_count', 'valid_x_lo', 'valid_x_hi',
)


def numerical_spec(data):
    out = {k: np.asarray(data[k]) for k in SPEC_KEYS if k in data}
    ids_of(out)
    return out


def subset(data, idx):
    n = len(data['equation_id'])
    return {k: np.asarray(v)[idx] if np.asarray(v).ndim and len(v) == n else v
            for k, v in data.items()}


def valid_bounds(data, domain_min=-48.0, domain_max=48.0):
    n = len(data['equation_id'])
    lo = np.maximum(np.asarray(data['valid_x_lo'], dtype=np.float64).reshape(-1), domain_min)
    hi = np.minimum(np.asarray(data['valid_x_hi'], dtype=np.float64).reshape(-1), domain_max)
    if lo.shape != (n,) or hi.shape != (n,) or np.any(~np.isfinite(lo) | ~np.isfinite(hi) | (lo >= hi)):
        raise IntegrityError('Invalid evaluation domain. No silent fallback or row deletion.')
    return lo, hi


def accepted(x, residual, lo, hi, tol):
    return np.isfinite(x) & np.isfinite(residual) & (x >= lo) & (x <= hi) & (residual <= tol)


def safe_abs(x):
    a = np.abs(np.asarray(x, dtype=np.float64))
    return np.where(np.isfinite(a), a, np.inf)


def wilson(successes: int, n: int, alpha=0.05):
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError((successes, n))
    z = NormalDist().inv_cdf(1 - alpha / 2)
    ph = successes / n; den = 1 + z*z/n
    mid = (ph + z*z/(2*n)) / den
    half = z / den * math.sqrt(ph*(1-ph)/n + z*z/(4*n*n))
    return max(0.0, mid-half), min(1.0, mid+half)


COUNT_KEYS = (
    'nf_search', 'nf_correction', 'nf_verification', 'nf_inside_derivative',
    'nd_requested', 'nd_native_fd', 'nd_complex_analytic', 'nd_additive_or_other',
    'nf_nonfinite', 'nf_raised', 'nd_nonfinite', 'nd_raised', 'nf_outside_domain',
)


class Meter:
    def __init__(self, spec, lo, hi):
        self.spec = spec
        ids = ids_of(spec)
        if len(ids) != 1:
            raise IntegrityError('A row Meter requires one equation.')
        self.eq_id = ids[0]
        self.lo, self.hi = float(lo), float(hi)
        self.phase = 'correction'
        self.derivative_depth = 0
        self.counts = dict.fromkeys(COUNT_KEYS, 0)

    def points(self, spec, x):
        if ids_of(spec) != [self.eq_id]:
            raise IntegrityError('Equation ownership changed inside the numerical evaluator.')
        # Routing metadata must never be lost in a derivative sub-call.
        for k in ('program_source_kind', 'complex_family_id', 'complex_params',
                  'program_op', 'program_value', 'affine_a', 'affine_b'):
            if k in self.spec:
                if k not in spec or not np.array_equal(spec[k], self.spec[k], equal_nan=True):
                    raise IntegrityError(f'Equation-defining field changed/lost: {k}')
        a = np.asarray(x, dtype=np.float64)
        if a.ndim < 1 or a.shape[0] != 1:
            raise IntegrityError(f'Expected (1, ...) evaluation input; got {a.shape}')
        return a


class CountedRuntime:
    """Single-thread/process hook around both wrapper and base evaluator aliases.

    It does not alter numerical functions, caching, step halving, tolerances or
    seed order. A finite-difference derivative's internal f calls are measured.
    """
    def __init__(self, ev):
        self.ev = ev
        self.old_f = ev.evaluate_equation
        self.old_df = ev.evaluate_derivative
        self.active: Meter | None = None
        self.saved = []

    def __enter__(self):
        # Some base functions resolve globals in a different module dict.
        namespaces = [vars(self.ev), self.old_f.__globals__, self.old_df.__globals__]
        if hasattr(self.ev, 'base'):
            namespaces.append(vars(self.ev.base))
        seen = set()
        for ns in namespaces:
            for key, old, new in [('evaluate_equation', self.old_f, self.f),
                                  ('evaluate_derivative', self.old_df, self.df)]:
                tag = (id(ns), key)
                if tag in seen:
                    continue
                seen.add(tag)
                if ns.get(key) is old:
                    self.saved.append((ns, key, ns[key])); ns[key] = new
        return self

    def __exit__(self, *exc):
        for ns, k, old in reversed(self.saved):
            ns[k] = old
        self.saved.clear()

    @contextlib.contextmanager
    def use(self, meter):
        old = self.active; self.active = meter
        try:
            yield
        finally:
            self.active = old

    def _call(self, kind, fn, spec, x, *args, **kwargs):
        m = self.active
        if m is None:
            raise IntegrityError('Unscoped numerical evaluator call.')
        a = m.points(spec, x); q = a.size
        if kind == 'f':
            m.counts['nf_' + m.phase] += q
            m.counts['nf_inside_derivative'] += q if m.derivative_depth else 0
            m.counts['nf_outside_domain'] += int(np.sum(np.isfinite(a) & ((a < m.lo) | (a > m.hi))))
        else:
            m.counts['nd_requested'] += q
            source = int(np.asarray(spec.get('program_source_kind', [0]))[0])
            key = {1: 'nd_complex_analytic', 2: 'nd_native_fd'}.get(source, 'nd_additive_or_other')
            m.counts[key] += q; m.derivative_depth += 1
        try:
            y = np.asarray(fn(spec, a, *args, **kwargs), dtype=np.float64)
            if y.shape != a.shape:
                raise IntegrityError(f'{kind} output shape {y.shape} differs from input {a.shape}')
            m.counts['nf_nonfinite' if kind == 'f' else 'nd_nonfinite'] += int((~np.isfinite(y)).sum())
            return y
        except Exception:
            m.counts['nf_raised' if kind == 'f' else 'nd_raised'] += q
            raise
        finally:
            if kind == 'df':
                m.derivative_depth -= 1

    def f(self, spec, x, *args, **kwargs):
        return self._call('f', self.old_f, spec, x, *args, **kwargs)

    def df(self, spec, x, *args, **kwargs):
        return self._call('df', self.old_df, spec, x, *args, **kwargs)


class RowFunction:
    def __init__(self, runtime, meter):
        self.runtime, self.meter = runtime, meter
        self.direct_f_requests = 0
        self.derivative_requests = 0

    def f(self, x):
        self.direct_f_requests += 1
        return float(self.runtime.f(self.meter.spec, np.asarray([x], dtype=np.float64))[0])

    def df(self, x):
        self.derivative_requests += 1
        return float(self.runtime.df(self.meter.spec, np.asarray([x], dtype=np.float64))[0])


OFFSETS9 = np.asarray([0.0, .25, -.25, .5, -.5, 1., -1., 2., -2.], dtype=np.float64)


def offsets10(center: float, midpoint: float):
    return np.r_[center + OFFSETS9, midpoint]


def random_uniform_seeds(eq_id: str, lo: float, hi: float, run: int, root_seed: int, budget=10):
    # Independent reproducible stream per equation/run, invariant to row order,
    # batching and smoke subsampling. Prefixes share one seed sequence.
    words = np.frombuffer(hashlib.sha256(eq_id.encode()).digest()[:16], dtype='<u4')
    ss = np.random.SeedSequence([int(root_seed), int(run), *map(int, words)])
    rng = np.random.Generator(np.random.PCG64(ss))
    return rng.uniform(lo, hi, size=budget)


def best_grid_seed(xs, ys, lo, hi):
    rank = safe_abs(ys).reshape(-1)
    xs = np.asarray(xs, dtype=np.float64).reshape(-1)
    rank[(xs < lo) | (xs > hi) | ~np.isfinite(xs)] = np.inf
    if np.all(~np.isfinite(rank)):
        return (lo + hi)/2, True
    return float(xs[int(np.argmin(rank))]), False


def ladder(runtime, solver, meter: Meter, seeds, budgets, tol, maxiter):
    """Measure common corrector once; retain identical standalone prefix costs.

    Each prefix gets exactly one independent final gate. Evaluation-only gates
    for OTHER prefixes are not added to a prefix's own online cost. Once the
    common solver returns a valid residual, all longer prefixes have the same
    early-stopped trajectory. No change to original solver stopping logic.
    """
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1)
    budgets = sorted(set(map(int, budgets)))
    if not budgets or budgets[0] < 1 or budgets[-1] > len(seeds):
        raise ValueError('Invalid prefix budgets')
    lo, hi = meter.lo, meter.hi
    fn = RowFunction(runtime, meter)
    best_x, best_r = float(np.clip(seeds[0], lo, hi)), np.inf
    iters, attempts = 0, 0
    snapshots = {}; solved = False
    with runtime.use(meter):
        for j, seed in enumerate(seeds[:budgets[-1]], 1):
            if not np.isfinite(seed):
                seed = (lo+hi)/2
            meter.phase = 'correction'
            x, r, it = solver(fn, float(np.clip(seed, lo, hi)), lo, hi, float(tol), int(maxiter))
            r = float(r) if math.isfinite(float(r)) else np.inf
            if r < best_r:
                best_x, best_r = float(x), r
            iters += int(it); attempts = j
            solved = bool(accepted(best_x, best_r, lo, hi, tol))
            if j in budgets or solved:
                record = {**meter.counts, 'x_final': best_x, 'solver_residual': best_r,
                          'iterations_solver_reported': iters, 'attempts': attempts,
                          'corrector_direct_f_requests': fn.direct_f_requests,
                          'derivative_requests': fn.derivative_requests}
                for b in budgets:
                    if b == j or (solved and b >= j):
                        snapshots[b] = dict(record)
            if solved:
                break
        for b, record in snapshots.items():
            gate = Meter(meter.spec, lo, hi); gate.phase = 'verification'
            with runtime.use(gate):
                try:
                    residual = float(safe_abs(runtime.f(gate.spec, np.asarray([record['x_final']])))[0])
                except Exception:
                    residual = np.inf
            for k in COUNT_KEYS:
                record[k] += gate.counts[k]
            record['residual'] = residual
            record['success'] = bool(accepted(record['x_final'], residual, lo, hi, tol))
    if set(snapshots) != set(budgets):
        raise IntegrityError(f'Missing ladder snapshots: {budgets} vs {list(snapshots)}')
    return snapshots


def empirical_frontier(rows, x='nf_total_accounted_mean', y='success_rate'):
    out = []
    for a in rows:
        if not math.isfinite(float(a[x])):
            continue
        dominated = any((b[x] <= a[x] and b[y] >= a[y] and (b[x] < a[x] or b[y] > a[y])) for b in rows)
        out.append({**a, 'empirically_nondominated': not dominated})
    return out
