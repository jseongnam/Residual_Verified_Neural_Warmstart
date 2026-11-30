#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Classical single-variable root-finding baselines for the complex product/
composition benchmark, with optional comparison against the learned fallback
agent.

The solver never uses roots_all/root_nearest while solving. Ground-truth roots
are used only after inference for evaluation.

Baseline methods
----------------
- bisect_scan
- brentq_scan
- ridder_scan
- toms748_scan
- newton_multistart
- secant_multistart
- hybrid_classical

The hybrid is a practical residual-gated cascade:
    exact grid hit
    -> TOMS748 on sign-change brackets
    -> safeguarded Newton from low-|f| seeds
    -> secant from neighboring seeds
    -> bounded minimization of |f| for tangent/even-multiplicity roots
    -> exact residual/domain validation

Outputs
-------
- baseline_comparison.csv / .json
- predictions/<method>.npz
- metrics/<method>.json
- family_metrics/<method>.csv
- optional fallback-agent row recomputed on the same equations
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import scipy
    from scipy.optimize import minimize_scalar, root_scalar
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "SciPy is required. Install it in torch_h100_env, e.g. "
        "pip install scipy"
    ) from exc


ALL_METHODS = (
    "bisect_scan",
    "brentq_scan",
    "ridder_scan",
    "toms748_scan",
    "newton_multistart",
    "secant_multistart",
    "hybrid_classical",
)

BRACKET_METHOD_MAP = {
    "bisect_scan": "bisect",
    "brentq_scan": "brentq",
    "ridder_scan": "ridder",
    "toms748_scan": "toms748",
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def import_module(path: Path, module_name: str):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def natural_key(path: Path) -> Tuple[int, ...]:
    values = re.findall(r"\d+", path.name)
    return tuple(int(value) for value in values) if values else (10**9,)


def discover_split_shards(data_dir: Path, split: str) -> List[Path]:
    data_dir = data_dir.expanduser().resolve()
    direct = sorted(data_dir.glob(f"{split}_shard*.npz"), key=natural_key)
    if direct:
        return direct

    files = sorted(data_dir.glob("*.npz"), key=natural_key)
    if len(files) >= 20:
        if split == "train":
            return files[:16]
        if split == "val":
            return files[16:18]
        if split == "test":
            return files[18:20]

    raise RuntimeError(
        f"Could not discover split={split!r} shards in {data_dir}. "
        f"NPZ count={len(files)}"
    )


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def normalize_id(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8", errors="replace")
    return str(value)


def subset_spec(data: Dict[str, np.ndarray], indices: np.ndarray) -> Dict[str, np.ndarray]:
    row_count = len(data["equation_id"])
    output: Dict[str, np.ndarray] = {}
    for key, value in data.items():
        array = np.asarray(value)
        if array.ndim >= 1 and len(array) == row_count:
            output[key] = array[indices]
        else:
            output[key] = array
    return output


def stratified_indices(
    template_ids: np.ndarray,
    maximum_samples: int,
    seed: int,
) -> np.ndarray:
    template_ids = np.asarray(template_ids)
    n = len(template_ids)
    if maximum_samples <= 0 or maximum_samples >= n:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    unique, counts = np.unique(template_ids, return_counts=True)
    allocation = np.floor(maximum_samples * counts / counts.sum()).astype(int)
    allocation = np.maximum(allocation, 1)

    while allocation.sum() > maximum_samples:
        candidates = np.flatnonzero(allocation > 1)
        if not len(candidates):
            break
        index = candidates[np.argmax(allocation[candidates])]
        allocation[index] -= 1

    while allocation.sum() < maximum_samples:
        capacity = counts - allocation
        index = int(np.argmax(capacity))
        if capacity[index] <= 0:
            break
        allocation[index] += 1

    selected: List[np.ndarray] = []
    for template_id, requested in zip(unique, allocation):
        candidates = np.flatnonzero(template_ids == template_id)
        requested = min(int(requested), len(candidates))
        selected.append(rng.choice(candidates, size=requested, replace=False))

    indices = np.concatenate(selected).astype(np.int64)
    rng.shuffle(indices)
    return indices


def residual_stats(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {
            "mean_residual": float("inf"),
            "median_residual": float("inf"),
            "p90_residual": float("inf"),
            "p99_residual": float("inf"),
            "max_residual": float("inf"),
        }
    return {
        "mean_residual": float(np.mean(finite)),
        "median_residual": float(np.median(finite)),
        "p90_residual": float(np.percentile(finite, 90)),
        "p99_residual": float(np.percentile(finite, 99)),
        "max_residual": float(np.max(finite)),
    }


def minimum_any_root_distance(
    prediction: np.ndarray,
    roots_all: np.ndarray,
    root_count: np.ndarray,
) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    roots_all = np.asarray(roots_all, dtype=np.float64)
    root_count = np.asarray(root_count, dtype=np.int64).reshape(-1)
    if roots_all.ndim == 1:
        roots_all = roots_all[:, None]
    valid = np.arange(roots_all.shape[1])[None, :] < root_count[:, None]
    valid &= np.isfinite(roots_all)
    distances = np.where(
        valid,
        np.abs(prediction[:, None] - roots_all),
        np.inf,
    )
    return np.min(distances, axis=1)


# ---------------------------------------------------------------------------
# Exact function wrappers and scan cache
# ---------------------------------------------------------------------------


@dataclass
class ScanRow:
    x: np.ndarray
    y: np.ndarray
    lower: float
    upper: float


class RowFunction:
    def __init__(self, evaluator, row_spec: Dict[str, np.ndarray]):
        self.evaluator = evaluator
        self.spec = row_spec
        self.function_evals = 0
        self.derivative_evals = 0

    def f(self, x: float) -> float:
        self.function_evals += 1
        value = self.evaluator.evaluate_equation(
            self.spec,
            np.asarray([x], dtype=np.float64),
        )[0]
        return float(value)

    def df(self, x: float) -> float:
        self.derivative_evals += 1
        value = self.evaluator.evaluate_derivative(
            self.spec,
            np.asarray([x], dtype=np.float64),
        )[0]
        return float(value)


def evaluate_scan_grid(
    evaluator,
    data: Dict[str, np.ndarray],
    grid_points: int,
    domain_min: float,
    domain_max: float,
    batch_size: int,
) -> Tuple[List[ScanRow], float]:
    n = len(data["equation_id"])
    lower_all = np.maximum(
        np.asarray(data["valid_x_lo"], dtype=np.float64),
        float(domain_min),
    )
    upper_all = np.minimum(
        np.asarray(data["valid_x_hi"], dtype=np.float64),
        float(domain_max),
    )
    if np.any(~np.isfinite(lower_all)) or np.any(~np.isfinite(upper_all)):
        raise RuntimeError("The benchmark requires finite valid domains.")
    if np.any(lower_all >= upper_all):
        bad = np.flatnonzero(lower_all >= upper_all)[:10]
        raise RuntimeError(f"Invalid domains at rows: {bad.tolist()}")

    t = np.linspace(0.0, 1.0, int(grid_points), dtype=np.float64)
    rows: List[Optional[ScanRow]] = [None] * n
    started = time.perf_counter()

    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        indices = np.arange(start, end, dtype=np.int64)
        sub = subset_spec(data, indices)
        lower = lower_all[start:end]
        upper = upper_all[start:end]
        x = lower[:, None] + (upper - lower)[:, None] * t[None, :]
        y = np.asarray(evaluator.evaluate_equation(sub, x), dtype=np.float64)
        if y.shape != x.shape:
            raise RuntimeError(
                f"Grid evaluator returned {y.shape}, expected {x.shape}"
            )
        for local, row_index in enumerate(indices):
            rows[int(row_index)] = ScanRow(
                x=x[local],
                y=y[local],
                lower=float(lower[local]),
                upper=float(upper[local]),
            )

    elapsed = time.perf_counter() - started
    return [row for row in rows if row is not None], elapsed


def finite_abs(value: float) -> float:
    return abs(value) if math.isfinite(value) else float("inf")


def update_best(
    best_x: float,
    best_r: float,
    candidate_x: float,
    function: RowFunction,
    lower: float,
    upper: float,
) -> Tuple[float, float]:
    if not math.isfinite(candidate_x) or candidate_x < lower or candidate_x > upper:
        return best_x, best_r
    try:
        candidate_r = finite_abs(function.f(float(candidate_x)))
    except Exception:
        return best_x, best_r
    if candidate_r < best_r or (
        candidate_r == best_r
        and finite_abs(candidate_x) < finite_abs(best_x)
    ):
        return float(candidate_x), float(candidate_r)
    return best_x, best_r


def grid_candidates(scan: ScanRow, tolerance: float) -> List[Tuple[float, float]]:
    finite = np.isfinite(scan.y)
    mask = finite & (np.abs(scan.y) <= tolerance)
    candidates = [
        (float(scan.x[index]), float(abs(scan.y[index])))
        for index in np.flatnonzero(mask)
    ]
    candidates.sort(key=lambda item: (abs(item[0]), item[1]))
    return candidates


def sign_change_brackets(scan: ScanRow, maximum: int) -> List[Tuple[float, float]]:
    x = scan.x
    y = scan.y
    finite = np.isfinite(y)
    brackets: List[Tuple[float, float, float, float]] = []
    for index in range(len(x) - 1):
        if not (finite[index] and finite[index + 1]):
            continue
        left_value = float(y[index])
        right_value = float(y[index + 1])
        if left_value == 0.0 or right_value == 0.0:
            continue
        if np.signbit(left_value) != np.signbit(right_value):
            left = float(x[index])
            right = float(x[index + 1])
            midpoint = 0.5 * (left + right)
            endpoint_score = min(abs(left_value), abs(right_value))
            brackets.append((abs(midpoint), endpoint_score, left, right))
    brackets.sort(key=lambda item: (item[0], item[1]))
    return [(item[2], item[3]) for item in brackets[:maximum]]


def low_residual_seed_indices(scan: ScanRow, maximum: int) -> List[int]:
    y_abs = np.abs(scan.y)
    y_abs = np.where(np.isfinite(y_abs), y_abs, np.inf)
    candidates: List[int] = []

    # Local minima of |f|.
    for index in range(1, len(y_abs) - 1):
        if y_abs[index] <= y_abs[index - 1] and y_abs[index] <= y_abs[index + 1]:
            candidates.append(index)

    # Always include global best, zero-nearest point, and endpoints.
    candidates.extend(
        [
            int(np.argmin(y_abs)),
            int(np.argmin(np.abs(scan.x))),
            0,
            len(scan.x) - 1,
        ]
    )

    unique = sorted(
        set(candidates),
        key=lambda index: (y_abs[index], abs(scan.x[index])),
    )
    return unique[:maximum]


def local_minimum_cells(scan: ScanRow, maximum: int) -> List[Tuple[float, float]]:
    y_abs = np.abs(scan.y)
    y_abs = np.where(np.isfinite(y_abs), y_abs, np.inf)
    cells: List[Tuple[float, float, float, float]] = []
    for index in range(1, len(y_abs) - 1):
        if y_abs[index] <= y_abs[index - 1] and y_abs[index] <= y_abs[index + 1]:
            cells.append(
                (
                    float(y_abs[index]),
                    abs(float(scan.x[index])),
                    float(scan.x[index - 1]),
                    float(scan.x[index + 1]),
                )
            )
    cells.sort(key=lambda item: (item[0], item[1]))
    return [(item[2], item[3]) for item in cells[:maximum]]


# ---------------------------------------------------------------------------
# Solver implementations
# ---------------------------------------------------------------------------


def solve_bracket_method(
    method: str,
    function: RowFunction,
    scan: ScanRow,
    residual_tol: float,
    root_xtol: float,
    root_rtol: float,
    maxiter: int,
    max_brackets: int,
) -> Tuple[float, float, int]:
    best_x = float("nan")
    best_r = float("inf")
    iterations = 0

    hits = grid_candidates(scan, residual_tol)
    if hits:
        return hits[0][0], hits[0][1], 0

    for left, right in sign_change_brackets(scan, max_brackets):
        try:
            result = root_scalar(
                function.f,
                bracket=(left, right),
                method=method,
                xtol=root_xtol,
                rtol=root_rtol,
                maxiter=maxiter,
            )
            iterations += int(getattr(result, "iterations", 0) or 0)
            if result.converged:
                best_x, best_r = update_best(
                    best_x,
                    best_r,
                    float(result.root),
                    function,
                    scan.lower,
                    scan.upper,
                )
                if best_r <= residual_tol:
                    break
        except Exception:
            continue

    # Preserve the best grid point even when no sign-changing bracket exists.
    seed_index = low_residual_seed_indices(scan, 1)[0]
    grid_x = float(scan.x[seed_index])
    grid_r = finite_abs(float(scan.y[seed_index]))
    if grid_r < best_r:
        best_x, best_r = grid_x, grid_r
    return best_x, best_r, iterations


def safeguarded_newton(
    function: RowFunction,
    x0: float,
    lower: float,
    upper: float,
    residual_tol: float,
    maxiter: int,
) -> Tuple[float, float, int]:
    x = float(np.clip(x0, lower, upper))
    try:
        fx = function.f(x)
    except Exception:
        return float("nan"), float("inf"), 0
    best_x, best_r = x, finite_abs(fx)

    for iteration in range(1, maxiter + 1):
        if best_r <= residual_tol:
            return best_x, best_r, iteration - 1
        try:
            dfx = function.df(x)
        except Exception:
            break
        if not math.isfinite(dfx) or abs(dfx) < 1e-14:
            break

        step = fx / dfx
        if not math.isfinite(step):
            break
        candidate = x - step

        # Keep the iteration in-domain and require non-increasing residual.
        accepted = False
        for _ in range(12):
            if candidate < lower or candidate > upper or not math.isfinite(candidate):
                step *= 0.5
                candidate = x - step
                continue
            try:
                candidate_f = function.f(candidate)
            except Exception:
                candidate_f = float("nan")
            if math.isfinite(candidate_f) and abs(candidate_f) <= abs(fx):
                accepted = True
                break
            step *= 0.5
            candidate = x - step

        if not accepted:
            break

        x = float(candidate)
        fx = float(candidate_f)
        residual = abs(fx)
        if residual < best_r:
            best_x, best_r = x, residual

    return best_x, best_r, maxiter


def solve_newton_multistart(
    function: RowFunction,
    scan: ScanRow,
    residual_tol: float,
    maxiter: int,
    seed_count: int,
) -> Tuple[float, float, int]:
    hits = grid_candidates(scan, residual_tol)
    if hits:
        return hits[0][0], hits[0][1], 0

    best_x = float("nan")
    best_r = float("inf")
    total_iterations = 0
    for index in low_residual_seed_indices(scan, seed_count):
        candidate_x, candidate_r, iterations = safeguarded_newton(
            function,
            float(scan.x[index]),
            scan.lower,
            scan.upper,
            residual_tol,
            maxiter,
        )
        total_iterations += iterations
        if candidate_r < best_r:
            best_x, best_r = candidate_x, candidate_r
        if best_r <= residual_tol:
            break

    return best_x, best_r, total_iterations


def solve_secant_multistart(
    function: RowFunction,
    scan: ScanRow,
    residual_tol: float,
    root_xtol: float,
    root_rtol: float,
    maxiter: int,
    seed_count: int,
) -> Tuple[float, float, int]:
    hits = grid_candidates(scan, residual_tol)
    if hits:
        return hits[0][0], hits[0][1], 0

    best_x = float("nan")
    best_r = float("inf")
    total_iterations = 0
    for index in low_residual_seed_indices(scan, seed_count):
        left_index = max(0, index - 1)
        right_index = min(len(scan.x) - 1, index + 1)
        x0 = float(scan.x[left_index])
        x1 = float(scan.x[right_index])
        if x0 == x1:
            continue
        try:
            result = root_scalar(
                function.f,
                x0=x0,
                x1=x1,
                method="secant",
                xtol=root_xtol,
                rtol=root_rtol,
                maxiter=maxiter,
            )
            total_iterations += int(getattr(result, "iterations", 0) or 0)
            if result.converged:
                best_x, best_r = update_best(
                    best_x,
                    best_r,
                    float(result.root),
                    function,
                    scan.lower,
                    scan.upper,
                )
                if best_r <= residual_tol:
                    break
        except Exception:
            continue

    # Retain best sampled point if secant does not converge.
    index = low_residual_seed_indices(scan, 1)[0]
    grid_r = finite_abs(float(scan.y[index]))
    if grid_r < best_r:
        best_x = float(scan.x[index])
        best_r = grid_r
    return best_x, best_r, total_iterations


def solve_bounded_minima(
    function: RowFunction,
    scan: ScanRow,
    residual_tol: float,
    root_xtol: float,
    maxiter: int,
    maximum_cells: int,
) -> Tuple[float, float, int]:
    best_x = float("nan")
    best_r = float("inf")
    total_iterations = 0

    for left, right in local_minimum_cells(scan, maximum_cells):
        if not (math.isfinite(left) and math.isfinite(right) and left < right):
            continue

        def objective(x: float) -> float:
            value = function.f(float(x))
            if not math.isfinite(value):
                return 1e300
            magnitude = min(abs(value), 1e150)
            return magnitude * magnitude

        try:
            result = minimize_scalar(
                objective,
                bounds=(left, right),
                method="bounded",
                options={"xatol": root_xtol, "maxiter": maxiter},
            )
            total_iterations += int(getattr(result, "nit", 0) or 0)
            if result.success:
                best_x, best_r = update_best(
                    best_x,
                    best_r,
                    float(result.x),
                    function,
                    scan.lower,
                    scan.upper,
                )
                if best_r <= residual_tol:
                    break
        except Exception:
            continue

    return best_x, best_r, total_iterations


def solve_hybrid_classical(
    function: RowFunction,
    scan: ScanRow,
    residual_tol: float,
    root_xtol: float,
    root_rtol: float,
    maxiter: int,
    max_brackets: int,
    seed_count: int,
    minimum_cells: int,
) -> Tuple[float, float, int, str]:
    hits = grid_candidates(scan, residual_tol)
    if hits:
        return hits[0][0], hits[0][1], 0, "grid_exact"

    best_x = float("nan")
    best_r = float("inf")
    total_iterations = 0
    accepted_stage = "grid_best"

    # 1) Robust bracketed solver.
    x, r, iterations = solve_bracket_method(
        "toms748",
        function,
        scan,
        residual_tol,
        root_xtol,
        root_rtol,
        maxiter,
        max_brackets,
    )
    total_iterations += iterations
    if r < best_r:
        best_x, best_r, accepted_stage = x, r, "toms748"
    if best_r <= residual_tol:
        return best_x, best_r, total_iterations, accepted_stage

    # 2) Derivative-aware local convergence.
    x, r, iterations = solve_newton_multistart(
        function,
        scan,
        residual_tol,
        maxiter,
        seed_count,
    )
    total_iterations += iterations
    if r < best_r:
        best_x, best_r, accepted_stage = x, r, "safeguarded_newton"
    if best_r <= residual_tol:
        return best_x, best_r, total_iterations, accepted_stage

    # 3) Derivative-free open method.
    x, r, iterations = solve_secant_multistart(
        function,
        scan,
        residual_tol,
        root_xtol,
        root_rtol,
        maxiter,
        seed_count,
    )
    total_iterations += iterations
    if r < best_r:
        best_x, best_r, accepted_stage = x, r, "secant"
    if best_r <= residual_tol:
        return best_x, best_r, total_iterations, accepted_stage

    # 4) Tangent/even-multiplicity fallback via local |f| minimization.
    x, r, iterations = solve_bounded_minima(
        function,
        scan,
        residual_tol,
        root_xtol,
        maxiter * 4,
        minimum_cells,
    )
    total_iterations += iterations
    if r < best_r:
        best_x, best_r, accepted_stage = x, r, "bounded_abs_min"

    # 5) One Newton polishing pass from the minimizer.
    if math.isfinite(best_x) and best_r > residual_tol:
        x, r, iterations = safeguarded_newton(
            function,
            best_x,
            scan.lower,
            scan.upper,
            residual_tol,
            maxiter,
        )
        total_iterations += iterations
        if r < best_r:
            best_x, best_r, accepted_stage = x, r, "minimize_then_newton"

    return best_x, best_r, total_iterations, accepted_stage


# ---------------------------------------------------------------------------
# Benchmark execution and evaluation
# ---------------------------------------------------------------------------


def evaluate_predictions(
    method: str,
    prediction: np.ndarray,
    residual: np.ndarray,
    data: Dict[str, np.ndarray],
    residual_tol: float,
    solver_seconds: float,
    scan_seconds: float,
    function_evals: np.ndarray,
    derivative_evals: np.ndarray,
    iterations: np.ndarray,
    accepted_stage: np.ndarray,
) -> Dict[str, Any]:
    prediction = np.asarray(prediction, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    lower = np.asarray(data["valid_x_lo"], dtype=np.float64)
    upper = np.asarray(data["valid_x_hi"], dtype=np.float64)
    domain_valid = (
        np.isfinite(prediction)
        & (prediction >= lower)
        & (prediction <= upper)
    )
    success = domain_valid & np.isfinite(residual) & (residual <= residual_tol)
    target = np.asarray(data["root_nearest"], dtype=np.float64)
    any_distance = minimum_any_root_distance(
        prediction,
        data["roots_all"],
        data["root_count"],
    )
    n = len(prediction)
    total_seconds = float(scan_seconds + solver_seconds)

    result: Dict[str, Any] = {
        "method": method,
        "category": "classical",
        "n": int(n),
        "residual_tol": float(residual_tol),
        "residual_success_rate": float(success.mean()),
        "failure_count": int((~success).sum()),
        "failure_rate": float((~success).mean()),
        "target_acc_1e-3": float((np.abs(prediction - target) <= 1e-3).mean()),
        "any_root_acc_1e-6": float((any_distance <= 1e-6).mean()),
        "any_root_acc_1e-3": float((any_distance <= 1e-3).mean()),
        "scan_seconds": float(scan_seconds),
        "solver_seconds": float(solver_seconds),
        "total_compute_seconds": total_seconds,
        "mean_ms_per_equation": 1000.0 * total_seconds / max(n, 1),
        "function_evals_mean": float(np.mean(function_evals)),
        "function_evals_p90": float(np.percentile(function_evals, 90)),
        "derivative_evals_mean": float(np.mean(derivative_evals)),
        "iterations_mean": float(np.mean(iterations)),
        "scipy_version": scipy.__version__,
    }
    result.update(residual_stats(residual))

    unique_stages, stage_counts = np.unique(accepted_stage, return_counts=True)
    result["accepted_stage_counts"] = {
        str(stage): int(count)
        for stage, count in zip(unique_stages.tolist(), stage_counts.tolist())
    }
    result["success_mask"] = success
    result["any_root_distance"] = any_distance
    return result


def run_method(
    method: str,
    evaluator,
    data: Dict[str, np.ndarray],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    n = len(data["equation_id"])
    print(f"\n{'=' * 80}\nBASELINE: {method}\n{'=' * 80}")

    scans, scan_seconds = evaluate_scan_grid(
        evaluator,
        data,
        args.grid_points,
        args.domain_min,
        args.domain_max,
        args.scan_batch_size,
    )

    prediction = np.full(n, np.nan, dtype=np.float64)
    residual = np.full(n, np.inf, dtype=np.float64)
    function_evals = np.full(n, args.grid_points, dtype=np.int64)
    derivative_evals = np.zeros(n, dtype=np.int64)
    iterations = np.zeros(n, dtype=np.int64)
    accepted_stage = np.full(n, "unresolved", dtype="<U48")

    started = time.perf_counter()
    for row in range(n):
        row_spec = subset_spec(data, np.asarray([row], dtype=np.int64))
        function = RowFunction(evaluator, row_spec)
        scan = scans[row]

        if method in BRACKET_METHOD_MAP:
            x, r, iteration_count = solve_bracket_method(
                BRACKET_METHOD_MAP[method],
                function,
                scan,
                args.residual_tol,
                args.root_xtol,
                args.root_rtol,
                args.maxiter,
                args.max_brackets,
            )
            stage = BRACKET_METHOD_MAP[method]
        elif method == "newton_multistart":
            x, r, iteration_count = solve_newton_multistart(
                function,
                scan,
                args.residual_tol,
                args.maxiter,
                args.seed_count,
            )
            stage = "safeguarded_newton"
        elif method == "secant_multistart":
            x, r, iteration_count = solve_secant_multistart(
                function,
                scan,
                args.residual_tol,
                args.root_xtol,
                args.root_rtol,
                args.maxiter,
                args.seed_count,
            )
            stage = "secant"
        elif method == "hybrid_classical":
            x, r, iteration_count, stage = solve_hybrid_classical(
                function,
                scan,
                args.residual_tol,
                args.root_xtol,
                args.root_rtol,
                args.maxiter,
                args.max_brackets,
                args.seed_count,
                args.minimum_cells,
            )
        else:
            raise ValueError(method)

        prediction[row] = x
        residual[row] = r
        function_evals[row] += function.function_evals
        derivative_evals[row] = function.derivative_evals
        iterations[row] = iteration_count
        accepted_stage[row] = stage

        if (row + 1) % max(1, args.progress_every) == 0 or row + 1 == n:
            current_success = np.isfinite(residual[: row + 1]) & (
                residual[: row + 1] <= args.residual_tol
            )
            print(
                f"{method}: {row + 1}/{n} "
                f"success={100.0 * current_success.mean():.4f}%",
                flush=True,
            )

    solver_seconds = time.perf_counter() - started
    metrics = evaluate_predictions(
        method,
        prediction,
        residual,
        data,
        args.residual_tol,
        solver_seconds,
        scan_seconds,
        function_evals,
        derivative_evals,
        iterations,
        accepted_stage,
    )

    arrays = {
        "prediction": prediction,
        "residual": residual,
        "success": metrics.pop("success_mask"),
        "any_root_distance": metrics.pop("any_root_distance"),
        "function_evals": function_evals,
        "derivative_evals": derivative_evals,
        "iterations": iterations,
        "accepted_stage": accepted_stage,
    }
    return metrics, arrays


def family_metrics(
    method: str,
    arrays: Dict[str, np.ndarray],
    data: Dict[str, np.ndarray],
    residual_tol: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    prediction = arrays["prediction"]
    residual = arrays["residual"]
    success = arrays["success"]
    any_distance = arrays["any_root_distance"]

    for template_id in np.unique(data["template_id"]):
        mask = np.asarray(data["template_id"]) == template_id
        family_id = int(template_id) - 28 if int(template_id) >= 28 else -1
        rows.append(
            {
                "method": method,
                "template_id": int(template_id),
                "complex_family_id": family_id,
                "family_group": int(np.asarray(data["family_group"])[mask][0]),
                "n": int(mask.sum()),
                "residual_success_rate": float(success[mask].mean()),
                "failure_count": int((~success[mask]).sum()),
                "any_root_acc_1e-6": float((any_distance[mask] <= 1e-6).mean()),
                "target_acc_1e-3": float(
                    (
                        np.abs(
                            prediction[mask]
                            - np.asarray(data["root_nearest"])[mask]
                        )
                        <= 1e-3
                    ).mean()
                ),
                "median_residual": float(np.median(residual[mask])),
                "p99_residual": float(np.percentile(residual[mask], 99)),
                "mean_function_evals": float(
                    np.mean(arrays["function_evals"][mask])
                ),
            }
        )
    return rows


def align_agent_predictions(
    agent_dir: Path,
    data: Dict[str, np.ndarray],
    residual_tol: float,
    agent_wall_seconds: Optional[float],
) -> Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
    prediction_path = agent_dir / "agent_predictions_test.npz"
    summary_path = agent_dir / "agent_summary_test.json"
    if not prediction_path.is_file():
        print(f"[AGENT SKIP] Missing {prediction_path}")
        return None

    with np.load(prediction_path, allow_pickle=False) as archive:
        prediction = np.asarray(archive["refined"], dtype=np.float64)
        residual = np.asarray(archive["residual"], dtype=np.float64)
        agent_ids = np.asarray(archive["equation_id"])
        accepted_stage = np.asarray(
            archive["accepted_stage"]
            if "accepted_stage" in archive.files
            else np.full(len(prediction), -1)
        )

    data_ids = np.asarray(data["equation_id"])
    mapping = {normalize_id(value): index for index, value in enumerate(agent_ids)}
    alignment = np.asarray(
        [mapping.get(normalize_id(value), -1) for value in data_ids],
        dtype=np.int64,
    )
    if np.any(alignment < 0):
        missing = data_ids[alignment < 0][:10]
        raise RuntimeError(
            "Agent predictions do not cover the benchmark equations. "
            f"Missing examples: {[normalize_id(value) for value in missing]}"
        )

    prediction = prediction[alignment]
    residual = residual[alignment]
    accepted_stage = accepted_stage[alignment]
    any_distance = minimum_any_root_distance(
        prediction,
        data["roots_all"],
        data["root_count"],
    )
    lower = np.asarray(data["valid_x_lo"], dtype=np.float64)
    upper = np.asarray(data["valid_x_hi"], dtype=np.float64)
    success = (
        np.isfinite(prediction)
        & np.isfinite(residual)
        & (prediction >= lower)
        & (prediction <= upper)
        & (residual <= residual_tol)
    )

    summary: Dict[str, Any] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    n = len(prediction)
    full_wall = (
        float(agent_wall_seconds)
        if agent_wall_seconds is not None
        else float(summary.get("end_to_end_wall_seconds", float("nan")))
    )
    local_seconds = float(summary.get("total_local_seconds", float("nan")))
    metric: Dict[str, Any] = {
        "method": "fallback_agent",
        "category": "learned_agent",
        "n": int(n),
        "residual_tol": float(residual_tol),
        "residual_success_rate": float(success.mean()),
        "failure_count": int((~success).sum()),
        "failure_rate": float((~success).mean()),
        "target_acc_1e-3": float(
            (
                np.abs(prediction - np.asarray(data["root_nearest"]))
                <= 1e-3
            ).mean()
        ),
        "any_root_acc_1e-6": float((any_distance <= 1e-6).mean()),
        "any_root_acc_1e-3": float((any_distance <= 1e-3).mean()),
        "scan_seconds": None,
        "solver_seconds": local_seconds,
        "total_compute_seconds": full_wall,
        "mean_ms_per_equation": (
            1000.0 * full_wall / n if math.isfinite(full_wall) else None
        ),
        "function_evals_mean": None,
        "function_evals_p90": None,
        "derivative_evals_mean": None,
        "iterations_mean": None,
        "scipy_version": None,
        "agent_local_seconds": local_seconds,
        "agent_wall_seconds": full_wall,
        "reported_wall_seconds": full_wall,
        "reported_mean_ms_per_equation": (
            1000.0 * full_wall / n if math.isfinite(full_wall) else None
        ),
        "stages_executed": summary.get("stages_executed"),
        "primary_success_rate": summary.get("primary_success_rate"),
        "failure_reduction_rate": summary.get("failure_reduction_rate"),
    }
    metric.update(residual_stats(residual))

    arrays = {
        "prediction": prediction,
        "residual": residual,
        "success": success,
        "any_root_distance": any_distance,
        "function_evals": np.full(n, np.nan),
        "derivative_evals": np.full(n, np.nan),
        "iterations": np.full(n, np.nan),
        "accepted_stage": accepted_stage,
    }
    return metric, arrays


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    project = Path("/root/project/dataset/math_agent_0731")
    parser = argparse.ArgumentParser(
        description="Classical root-finding baselines vs fallback agent."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project / "realworld_complex_ood_smoke",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--evaluator-code",
        type=Path,
        default=project / "predict" / "evaluate_program_global_local_pipeline.py",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=project / "predict" / "classical_baseline_vs_fallback_complex",
    )
    parser.add_argument(
        "--methods",
        default=",".join(ALL_METHODS),
        help="Comma-separated methods or 'all'.",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--domain-min", type=float, default=-48.0)
    parser.add_argument("--domain-max", type=float, default=48.0)
    parser.add_argument("--residual-tol", type=float, default=1e-10)
    parser.add_argument("--grid-points", type=int, default=513)
    parser.add_argument("--scan-batch-size", type=int, default=256)
    parser.add_argument("--max-brackets", type=int, default=16)
    parser.add_argument("--seed-count", type=int, default=12)
    parser.add_argument("--minimum-cells", type=int, default=12)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--root-xtol", type=float, default=1e-12)
    parser.add_argument("--root-rtol", type=float, default=1e-12)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--agent-dir", type=Path, default=None)
    parser.add_argument("--agent-wall-seconds", type=float, default=None)
    args = parser.parse_args()

    args.data_dir = args.data_dir.expanduser().resolve()
    args.evaluator_code = args.evaluator_code.expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()
    if args.agent_dir is not None:
        args.agent_dir = args.agent_dir.expanduser().resolve()

    if args.methods.strip().lower() == "all":
        args.method_list = list(ALL_METHODS)
    else:
        args.method_list = [
            item.strip()
            for item in args.methods.split(",")
            if item.strip()
        ]
    invalid = [method for method in args.method_list if method not in ALL_METHODS]
    if invalid:
        parser.error(f"Unknown methods: {invalid}. Choices: {ALL_METHODS}")
    if args.grid_points < 3:
        parser.error("--grid-points must be >= 3")
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = args.out_dir / "predictions"
    metric_dir = args.out_dir / "metrics"
    family_dir = args.out_dir / "family_metrics"
    for directory in (prediction_dir, metric_dir, family_dir):
        directory.mkdir(parents=True, exist_ok=True)

    evaluator = import_module(args.evaluator_code, "classical_baseline_evaluator")
    shards = discover_split_shards(args.data_dir, args.split)

    load_started = time.perf_counter()
    data = evaluator.load_test_data([str(path) for path in shards], max_samples=0)
    indices = stratified_indices(
        np.asarray(data["template_id"]),
        args.max_samples,
        args.seed,
    )
    if len(indices) != len(data["equation_id"]):
        data = subset_spec(data, indices)
    data_load_seconds = time.perf_counter() - load_started

    print("=" * 80)
    print("CLASSICAL ROOT BASELINE BENCHMARK")
    print("data dir           =", args.data_dir)
    print("split/shards       =", args.split, [path.name for path in shards])
    print("samples            =", len(data["equation_id"]))
    print("methods            =", args.method_list)
    print("grid points        =", args.grid_points)
    print("residual tolerance =", args.residual_tol)
    print("SciPy              =", scipy.__version__)
    print("data load seconds  =", data_load_seconds)
    print("=" * 80)

    comparison_rows: List[Dict[str, Any]] = []
    all_family_rows: List[Dict[str, Any]] = []

    for method in args.method_list:
        metrics, arrays = run_method(method, evaluator, data, args)
        metrics["data_load_seconds"] = data_load_seconds
        metrics["cold_estimated_seconds"] = (
            float(metrics["total_compute_seconds"]) + data_load_seconds
        )
        # Common comparison field: data loading + numerical solve.
        # Python import/startup overhead is not included for classical methods,
        # while the runner measures the agent as an external process.
        metrics["reported_wall_seconds"] = metrics["cold_estimated_seconds"]
        metrics["reported_mean_ms_per_equation"] = (
            1000.0 * metrics["reported_wall_seconds"]
            / max(int(metrics["n"]), 1)
        )
        comparison_rows.append(metrics)

        np.savez_compressed(
            prediction_dir / f"{safe_name(method)}.npz",
            **arrays,
            equation_id=np.asarray(data["equation_id"]),
            template_id=np.asarray(data["template_id"]),
            target=np.asarray(data["root_nearest"]),
        )
        atomic_json(metric_dir / f"{safe_name(method)}.json", metrics)

        rows = family_metrics(method, arrays, data, args.residual_tol)
        write_csv(family_dir / f"{safe_name(method)}.csv", rows)
        all_family_rows.extend(rows)

        print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if args.agent_dir is not None:
        agent_result = align_agent_predictions(
            args.agent_dir,
            data,
            args.residual_tol,
            args.agent_wall_seconds,
        )
        if agent_result is not None:
            agent_metrics, agent_arrays = agent_result
            comparison_rows.append(agent_metrics)
            rows = family_metrics(
                "fallback_agent",
                agent_arrays,
                data,
                args.residual_tol,
            )
            write_csv(family_dir / "fallback_agent.csv", rows)
            all_family_rows.extend(rows)
            atomic_json(metric_dir / "fallback_agent.json", agent_metrics)

    # Sort primarily by success, then speed.
    comparison_rows.sort(
        key=lambda row: (
            -float(row.get("residual_success_rate", 0.0) or 0.0),
            float(row.get("reported_wall_seconds", float("inf")) or float("inf")),
        )
    )

    write_csv(args.out_dir / "baseline_comparison.csv", comparison_rows)
    atomic_json(
        args.out_dir / "baseline_comparison.json",
        {
            "schema": "classical_vs_fallback_root_benchmark_v1",
            "data_dir": str(args.data_dir),
            "split": args.split,
            "shards": [str(path) for path in shards],
            "n": int(len(data["equation_id"])),
            "grid_points": int(args.grid_points),
            "residual_tol": float(args.residual_tol),
            "methods": comparison_rows,
        },
    )
    write_csv(args.out_dir / "family_comparison.csv", all_family_rows)

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)
    for row in comparison_rows:
        seconds = row.get("reported_wall_seconds")
        seconds_text = (
            f"{float(seconds):.4f}s"
            if seconds is not None and math.isfinite(float(seconds))
            else "n/a"
        )
        print(
            f"{row['method']:24s} "
            f"success={100.0 * float(row['residual_success_rate']):9.5f}% "
            f"fail={int(row['failure_count']):5d} "
            f"any@1e-6={100.0 * float(row['any_root_acc_1e-6']):9.5f}% "
            f"time={seconds_text}"
        )
    print("\nCSV :", args.out_dir / "baseline_comparison.csv")
    print("JSON:", args.out_dir / "baseline_comparison.json")


if __name__ == "__main__":
    main()