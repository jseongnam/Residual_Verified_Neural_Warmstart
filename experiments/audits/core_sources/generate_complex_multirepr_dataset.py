#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a 20-shard local-root training dataset with products/compositions.

Output is directly compatible with the existing train_root.py because it keeps
all representation keys and root_nearest. Extra prefix-program arrays preserve
the exact symbolic expression for the new global interval model and later exact
residual evaluation.

Default mixture:
    additive      35%
    product       25%
    composition   20%
    mixed          10%
    IEEE legacy    10%

Critical anti-leakage rule:
    equation is sampled first -> exact root check -> representations are built.
No root is inserted into the equation and no coefficient/constant is chosen from
a target root.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.fft import dct
from scipy.optimize import brentq, minimize_scalar


DOMAIN_LO = -0.5
DOMAIN_HI = 0.5
MAX_ROOTS = 16
ROOT_SCAN_N = 513
ROOT_RESID_TOL = 1e-10
ROOT_DEDUP_TOL = 2e-8
ROOT_XTOL = 1e-14

FOURIER_SAMPLE_N = 128
CHEB_SAMPLE_N = 128
MAX_ABS_REPRESENTATION = 1e25

DEFAULT_GROUP_WEIGHTS = np.asarray([0.35, 0.25, 0.20, 0.10, 0.10], dtype=np.float64)


def import_runtime(path: Path):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("expression_program_runtime", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def split_for_shard(shard_id: int, num_shards: int) -> str:
    if num_shards == 20:
        if shard_id < 16:
            return "train"
        if shard_id < 18:
            return "val"
        return "test"
    fraction = shard_id / max(1, num_shards)
    if fraction < 0.8:
        return "train"
    if fraction < 0.9:
        return "val"
    return "test"


def numeric_derivative(runtime, node, x: float) -> float:
    h = 1e-6
    left = max(DOMAIN_LO, x - h)
    right = min(DOMAIN_HI, x + h)
    if right <= left:
        return float("nan")
    return float((runtime.evaluate(node, right) - runtime.evaluate(node, left)) / (right - left))


def deduplicate(values: Iterable[float], tolerance: float = ROOT_DEDUP_TOL) -> List[float]:
    finite = sorted(float(value) for value in values if math.isfinite(float(value)))
    output: List[float] = []
    for value in finite:
        if not output or abs(value - output[-1]) > tolerance:
            output.append(value)
        else:
            output[-1] = 0.5 * (output[-1] + value)
    return output


def find_true_roots(runtime, node) -> List[float]:
    xs = np.linspace(DOMAIN_LO, DOMAIN_HI, ROOT_SCAN_N, dtype=np.float64)
    ys = np.asarray(runtime.evaluate(node, xs), dtype=np.float64)

    if not np.all(np.isfinite(ys)):
        return []

    amplitude = float(np.max(np.abs(ys)))
    spread = float(np.ptp(ys))
    if amplitude < 1e-9 or spread < 1e-8 or amplitude > 1e10:
        return []

    roots: List[float] = []
    scale = max(1.0, amplitude)
    grid_hit = np.flatnonzero(np.abs(ys) <= 1e-12 * scale)
    roots.extend(xs[grid_hit].astype(float).tolist())

    finite_pairs = np.isfinite(ys[:-1]) & np.isfinite(ys[1:])
    sign_changes = np.flatnonzero(
        finite_pairs & (np.signbit(ys[:-1]) != np.signbit(ys[1:]))
    )

    def scalar(z: float) -> float:
        return float(runtime.evaluate(node, float(z)))

    for index in sign_changes:
        left = float(xs[index])
        right = float(xs[index + 1])
        try:
            root = brentq(scalar, left, right, xtol=ROOT_XTOL, rtol=1e-14, maxiter=100)
            if abs(scalar(root)) <= ROOT_RESID_TOL * 10:
                roots.append(float(root))
        except (ValueError, RuntimeError, FloatingPointError, OverflowError):
            pass

    # Conservative even/tangent root recovery.
    absolute = np.abs(ys)
    local_minimum = np.flatnonzero(
        (absolute[1:-1] <= absolute[:-2])
        & (absolute[1:-1] <= absolute[2:])
    ) + 1
    threshold = max(1e-6, 1e-4 * scale)
    local_minimum = local_minimum[absolute[local_minimum] <= threshold]

    for index in local_minimum[:12]:
        left = float(xs[index - 1])
        right = float(xs[index + 1])
        try:
            result = minimize_scalar(
                lambda value: scalar(float(value)) ** 2,
                bounds=(left, right),
                method="bounded",
                options={"xatol": 1e-14, "maxiter": 100},
            )
            root = float(result.x)
            if result.success and abs(scalar(root)) <= ROOT_RESID_TOL:
                roots.append(root)
        except (ValueError, RuntimeError, FloatingPointError, OverflowError):
            pass

    verified = []
    for root in deduplicate(roots):
        residual = abs(scalar(root))
        if DOMAIN_LO - 1e-12 <= root <= DOMAIN_HI + 1e-12 and residual <= ROOT_RESID_TOL * 10:
            verified.append(float(root))

    if len(verified) > MAX_ROOTS:
        order = np.argsort(np.abs(np.asarray(verified)))[:MAX_ROOTS]
        verified = sorted(np.asarray(verified)[order].astype(float).tolist())
    return verified


# ---------------------------------------------------------------------
# Multi-representation construction
# ---------------------------------------------------------------------

_CHEB_INDEX = np.arange(CHEB_SAMPLE_N, dtype=np.float64)
CHEB_T = np.cos(np.pi * (_CHEB_INDEX + 0.5) / CHEB_SAMPLE_N)
CHEB_X = 0.5 * CHEB_T
FOURIER_X = np.linspace(DOMAIN_LO, DOMAIN_HI, FOURIER_SAMPLE_N, endpoint=False, dtype=np.float64)


def chebyshev_and_taylor(runtime, node, degree: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """Numerically project the exact smooth function and return Cheb + power coefficients.

    Chebyshev coefficients represent f(x)=sum c_k T_k(2x). They are converted
    to a power polynomial in x; those ascending coefficients are used as the
    Taylor/Maclaurin representation. The same deterministic projection must be
    used at evaluation time for exact train/inference consistency.
    """
    y = np.asarray(runtime.evaluate(node, CHEB_X), dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise FloatingPointError("non-finite Chebyshev samples")

    transformed = dct(y, type=2, norm=None)
    cheb = transformed[: degree + 1] / CHEB_SAMPLE_N
    cheb[0] *= 0.5

    # p(t), t=2x -> p_x[k] = p_t[k] * 2^k
    polynomial_t = np.polynomial.Chebyshev(cheb).convert(kind=np.polynomial.Polynomial)
    power_t = np.asarray(polynomial_t.coef, dtype=np.float64)
    power_x = np.zeros(degree + 1, dtype=np.float64)
    length = min(len(power_t), degree + 1)
    powers_of_two = np.exp2(np.arange(length, dtype=np.float64))
    power_x[:length] = power_t[:length] * powers_of_two

    if not np.all(np.isfinite(power_x)) or np.max(np.abs(power_x)) > MAX_ABS_REPRESENTATION:
        raise FloatingPointError("unstable power/Taylor coefficients")
    return cheb.astype(np.float64), power_x


def pade_from_taylor(c: np.ndarray, order: int) -> Tuple[np.ndarray, np.ndarray, bool, float]:
    m = n = int(order)
    if len(c) < m + n + 1:
        raise ValueError("insufficient Taylor coefficients")

    matrix = np.empty((n, n), dtype=np.float64)
    rhs = np.empty(n, dtype=np.float64)
    for row, k in enumerate(range(m + 1, m + n + 1)):
        rhs[row] = -c[k]
        for j in range(1, n + 1):
            matrix[row, j - 1] = c[k - j]

    try:
        condition = float(np.linalg.cond(matrix))
        q_tail, *_ = np.linalg.lstsq(matrix, rhs, rcond=1e-12)
        denominator = np.concatenate(([1.0], q_tail))
        numerator = np.zeros(m + 1, dtype=np.float64)
        for k in range(m + 1):
            numerator[k] = sum(
                denominator[j] * c[k - j]
                for j in range(0, min(k, n) + 1)
            )

        valid = bool(
            np.all(np.isfinite(numerator))
            and np.all(np.isfinite(denominator))
            and np.max(np.abs(numerator)) <= MAX_ABS_REPRESENTATION
            and np.max(np.abs(denominator)) <= MAX_ABS_REPRESENTATION
        )
        log_condition = float(np.log10(condition)) if np.isfinite(condition) and condition > 0 else 99.0
        if valid:
            return numerator, denominator, True, log_condition
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        pass

    numerator = np.zeros(m + 1, dtype=np.float64)
    denominator = np.zeros(n + 1, dtype=np.float64)
    denominator[0] = 1.0
    return numerator, denominator, False, 99.0


def pade_den_minabs(denominator: np.ndarray) -> float:
    x = np.linspace(DOMAIN_LO, DOMAIN_HI, 129, dtype=np.float64)
    values = np.polynomial.polynomial.polyval(x, denominator)
    return float(np.min(np.abs(values)))


def fourier_coefficients(runtime, node, kmax: int = 40) -> np.ndarray:
    y = np.asarray(runtime.evaluate(node, FOURIER_X), dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise FloatingPointError("non-finite Fourier samples")
    coefficients = np.fft.rfft(y) / FOURIER_SAMPLE_N
    a0 = coefficients[0].real
    cosine = 2.0 * coefficients[1 : kmax + 1].real
    sine = -2.0 * coefficients[1 : kmax + 1].imag
    output = np.concatenate(([a0], cosine, sine))
    if np.max(np.abs(output)) > MAX_ABS_REPRESENTATION:
        raise FloatingPointError("unstable Fourier coefficients")
    return output.astype(np.float64)


def build_representations(runtime, node) -> Dict[str, np.ndarray | float | int]:
    cheb40, taylor40 = chebyshev_and_taylor(runtime, node, 40)
    pade10_num, pade10_den, valid10, cond10 = pade_from_taylor(taylor40[:21], 10)
    pade20_num, pade20_den, valid20, cond20 = pade_from_taylor(taylor40, 20)
    fourier40 = fourier_coefficients(runtime, node, 40)

    return {
        "X_taylor_10": taylor40[:11],
        "X_taylor_25": taylor40[:26],
        "X_taylor_40": taylor40,
        "X_pade_10_num": pade10_num,
        "X_pade_10_den": pade10_den,
        "X_pade_20_num": pade20_num,
        "X_pade_20_den": pade20_den,
        "pade_10_valid": int(valid10),
        "pade_20_valid": int(valid20),
        "pade_10_log10_cond": cond10,
        "pade_20_log10_cond": cond20,
        "pade_10_den_minabs": pade_den_minabs(pade10_den),
        "pade_20_den_minabs": pade_den_minabs(pade20_den),
        "X_fourier_20": np.concatenate((fourier40[:21], fourier40[41:61])),
        "X_fourier_40": fourier40,
        "X_cheb_20": cheb40[:21],
        "X_cheb_40": cheb40,
    }


# ---------------------------------------------------------------------
# Shard buffers
# ---------------------------------------------------------------------

def allocate_buffers(runtime, n: int) -> Dict[str, np.ndarray]:
    max_nodes = runtime.MAX_PROGRAM_NODES
    return {
        "program_op": np.zeros((n, max_nodes), dtype=np.uint8),
        "program_value": np.zeros((n, max_nodes), dtype=np.float32),
        "program_node_count": np.zeros(n, dtype=np.uint8),
        "program_depth": np.zeros(n, dtype=np.uint8),
        "structure_group": np.zeros(n, dtype=np.uint8),
        "structure_id": np.zeros(n, dtype=np.int16),
        "equation_id": np.zeros(n, dtype=np.int64),
        "valid_x_lo": np.full(n, DOMAIN_LO, dtype=np.float32),
        "valid_x_hi": np.full(n, DOMAIN_HI, dtype=np.float32),
        "roots_all": np.full((n, MAX_ROOTS), np.nan, dtype=np.float64),
        "root_count": np.zeros(n, dtype=np.uint8),
        "root_nearest": np.zeros(n, dtype=np.float64),
        "root_residual": np.zeros(n, dtype=np.float64),
        "root_derivative_abs": np.zeros(n, dtype=np.float32),
        "X_taylor_10": np.empty((n, 11), dtype=np.float32),
        "X_taylor_25": np.empty((n, 26), dtype=np.float32),
        "X_taylor_40": np.empty((n, 41), dtype=np.float32),
        "X_pade_10_num": np.empty((n, 11), dtype=np.float32),
        "X_pade_10_den": np.empty((n, 11), dtype=np.float32),
        "X_pade_20_num": np.empty((n, 21), dtype=np.float32),
        "X_pade_20_den": np.empty((n, 21), dtype=np.float32),
        "pade_10_valid": np.empty(n, dtype=np.uint8),
        "pade_20_valid": np.empty(n, dtype=np.uint8),
        "pade_10_log10_cond": np.empty(n, dtype=np.float32),
        "pade_20_log10_cond": np.empty(n, dtype=np.float32),
        "pade_10_den_minabs": np.empty(n, dtype=np.float32),
        "pade_20_den_minabs": np.empty(n, dtype=np.float32),
        "X_fourier_20": np.empty((n, 41), dtype=np.float32),
        "X_fourier_40": np.empty((n, 81), dtype=np.float32),
        "X_cheb_20": np.empty((n, 21), dtype=np.float32),
        "X_cheb_40": np.empty((n, 41), dtype=np.float32),
    }


def store_sample(
    runtime,
    buffers: Dict[str, np.ndarray],
    index: int,
    node,
    group: int,
    structure_id: int,
    roots: Sequence[float],
    representations: Dict[str, np.ndarray | float | int],
    equation_id: int,
) -> None:
    program_op, program_value, count = runtime.encode_prefix(node)
    runtime.validate_program(program_op, count)

    buffers["program_op"][index] = program_op
    buffers["program_value"][index] = program_value
    buffers["program_node_count"][index] = count
    buffers["program_depth"][index] = runtime.depth(node)
    buffers["structure_group"][index] = group
    buffers["structure_id"][index] = structure_id
    buffers["equation_id"][index] = equation_id

    root_array = np.asarray(roots[:MAX_ROOTS], dtype=np.float64)
    buffers["roots_all"][index, : len(root_array)] = root_array
    buffers["root_count"][index] = len(root_array)
    nearest = float(root_array[np.argmin(np.abs(root_array))])
    buffers["root_nearest"][index] = nearest
    buffers["root_residual"][index] = abs(float(runtime.evaluate(node, nearest)))
    buffers["root_derivative_abs"][index] = abs(numeric_derivative(runtime, node, nearest))

    for key in (
        "X_taylor_10", "X_taylor_25", "X_taylor_40",
        "X_pade_10_num", "X_pade_10_den", "X_pade_20_num", "X_pade_20_den",
        "X_fourier_20", "X_fourier_40", "X_cheb_20", "X_cheb_40",
    ):
        buffers[key][index] = np.asarray(representations[key], dtype=np.float32)

    for key in (
        "pade_10_valid", "pade_20_valid", "pade_10_log10_cond",
        "pade_20_log10_cond", "pade_10_den_minabs", "pade_20_den_minabs",
    ):
        buffers[key][index] = representations[key]


def group_targets(total: int, weights: np.ndarray) -> np.ndarray:
    raw = total * weights / weights.sum()
    targets = np.floor(raw).astype(int)
    remainder = total - int(targets.sum())
    if remainder > 0:
        order = np.argsort(-(raw - targets))
        targets[order[:remainder]] += 1
    return targets


def atomic_save_npz(path: Path, payload: Dict[str, np.ndarray], compressed: bool) -> None:
    temporary = path.with_suffix(".tmp.npz")
    save_function = np.savez_compressed if compressed else np.savez
    save_function(temporary, **payload)
    os.replace(temporary, path)


def generate_shard(
    runtime_path: str,
    shard_id: int,
    num_shards: int,
    per_shard: int,
    output_dir: str,
    base_seed: int,
    group_weights: Sequence[float],
    compressed: bool,
    overwrite: bool,
) -> Dict:
    runtime = import_runtime(Path(runtime_path))
    split = split_for_shard(shard_id, num_shards)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / f"{split}_shard_{shard_id:02d}_{per_shard:06d}.npz"
    stats_path = output_path.with_suffix(".json")

    if output_path.exists() and stats_path.exists() and not overwrite:
        return {"shard_id": shard_id, "split": split, "status": "skipped", "path": str(output_path)}

    rng = np.random.default_rng(base_seed + shard_id * 1_000_003)
    buffers = allocate_buffers(runtime, per_shard)
    targets = group_targets(per_shard, np.asarray(group_weights, dtype=np.float64))
    accepted_by_group = np.zeros(len(targets), dtype=np.int64)
    proposed_by_group = np.zeros(len(targets), dtype=np.int64)
    representation_failures = 0
    node_overflow_failures = 0
    accepted = 0
    examples = []
    started = time.time()

    group_schedule = np.concatenate([
        np.full(target, group, dtype=np.int16)
        for group, target in enumerate(targets)
    ])
    rng.shuffle(group_schedule)

    for desired_group in group_schedule:
        group = int(desired_group)
        while True:
            proposed_by_group[group] += 1
            node, structure_id, description = runtime.sample_expression(rng, group)

            if runtime.node_count(node) > runtime.MAX_PROGRAM_NODES:
                node_overflow_failures += 1
                continue

            roots = find_true_roots(runtime, node)
            if not roots:
                continue

            try:
                representations = build_representations(runtime, node)
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                representation_failures += 1
                continue

            equation_id = int(shard_id * 10_000_000 + accepted)
            store_sample(
                runtime,
                buffers,
                accepted,
                node,
                group,
                structure_id,
                roots,
                representations,
                equation_id,
            )
            accepted_by_group[group] += 1

            if len(examples) < 12:
                examples.append({
                    "group": runtime.GROUP_NAMES[group],
                    "structure_id": int(structure_id),
                    "description": description,
                    "expression": runtime.to_string(node),
                    "roots": [float(root) for root in roots],
                })

            accepted += 1
            if accepted % 1000 == 0:
                elapsed = max(time.time() - started, 1e-9)
                print(
                    f"[shard {shard_id:02d} {split}] accepted={accepted:,}/{per_shard:,} "
                    f"rate={accepted / elapsed:.2f}/s proposed={int(proposed_by_group.sum()):,}",
                    flush=True,
                )
            break

    metadata = {
        "schema": "complex_multirepr_local_v1",
        "domain": [DOMAIN_LO, DOMAIN_HI],
        "max_program_nodes": runtime.MAX_PROGRAM_NODES,
        "num_ops": runtime.NUM_OPS,
        "op_names": runtime.OP_NAMES,
        "group_names": runtime.GROUP_NAMES,
        "group_weights": list(map(float, group_weights)),
        "anti_leakage": "sample equation -> exact root check -> build representations",
        "taylor_note": "degree-40 Chebyshev projection converted to power/Maclaurin coefficients",
        "seed": int(base_seed + shard_id * 1_000_003),
        "shard_id": shard_id,
        "split": split,
    }
    buffers["domain"] = np.asarray([DOMAIN_LO, DOMAIN_HI], dtype=np.float64)
    buffers["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False))

    atomic_save_npz(output_path, buffers, compressed)

    elapsed = time.time() - started
    stats = {
        "shard_id": shard_id,
        "split": split,
        "accepted": int(accepted),
        "target_by_group": {
            runtime.GROUP_NAMES[index]: int(targets[index])
            for index in range(len(targets))
        },
        "accepted_by_group": {
            runtime.GROUP_NAMES[index]: int(accepted_by_group[index])
            for index in range(len(targets))
        },
        "proposed_by_group": {
            runtime.GROUP_NAMES[index]: int(proposed_by_group[index])
            for index in range(len(targets))
        },
        "acceptance_rate_by_group": {
            runtime.GROUP_NAMES[index]: float(accepted_by_group[index] / max(proposed_by_group[index], 1))
            for index in range(len(targets))
        },
        "representation_failures": int(representation_failures),
        "node_overflow_failures": int(node_overflow_failures),
        "elapsed_seconds": float(elapsed),
        "accepted_per_second": float(accepted / max(elapsed, 1e-9)),
        "examples": examples,
        "output": str(output_path),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def validate_dataset(runtime, output_dir: Path, num_shards: int) -> Dict:
    files = sorted(output_dir.glob("*_shard_*.npz"))
    if len(files) != num_shards:
        raise RuntimeError(f"Expected {num_shards} shards, found {len(files)}")

    totals = {name: 0 for name in runtime.GROUP_NAMES.values()}
    row_total = 0
    maximum_root_residual = 0.0
    maximum_nodes = 0

    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {
                "program_op", "program_value", "program_node_count", "structure_group",
                "roots_all", "root_count", "root_nearest",
                "X_taylor_10", "X_taylor_25", "X_taylor_40",
                "X_pade_10_num", "X_pade_10_den", "X_pade_20_num", "X_pade_20_den",
                "X_fourier_20", "X_fourier_40", "X_cheb_20", "X_cheb_40",
            }
            missing = required - set(data.files)
            if missing:
                raise KeyError(f"{path}: missing {sorted(missing)}")

            n = len(data["root_nearest"])
            row_total += n
            maximum_nodes = max(maximum_nodes, int(np.max(data["program_node_count"])))
            if not np.all(np.isfinite(data["root_nearest"])):
                raise RuntimeError(f"{path}: non-finite root_nearest")
            if np.any(data["root_nearest"] < DOMAIN_LO) or np.any(data["root_nearest"] > DOMAIN_HI):
                raise RuntimeError(f"{path}: root_nearest outside local domain")
            maximum_root_residual = max(maximum_root_residual, float(np.max(data["root_residual"])))

            groups, counts = np.unique(data["structure_group"], return_counts=True)
            for group, count in zip(groups, counts):
                totals[runtime.GROUP_NAMES[int(group)]] += int(count)

    report = {
        "schema": "complex_multirepr_local_v1",
        "files": len(files),
        "rows": row_total,
        "group_counts": totals,
        "maximum_program_nodes": maximum_nodes,
        "maximum_stored_root_residual": maximum_root_residual,
    }
    if maximum_root_residual > 1e-9:
        raise RuntimeError(f"Root residual validation failed: {report}")
    return report


def parse_group_weights(text: str) -> np.ndarray:
    parts = [float(value.strip()) for value in text.split(",") if value.strip()]
    if len(parts) != 5 or any(value < 0 for value in parts) or sum(parts) <= 0:
        raise ValueError("--group-weights must contain five nonnegative comma-separated values")
    values = np.asarray(parts, dtype=np.float64)
    return values / values.sum()


def main() -> None:
    project = Path("/root/project/dataset/math_agent_0731")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-code", type=Path, default=project / "complex_training" / "expression_program.py")
    parser.add_argument("--out-dir", type=Path, default=project / "data" / "equation_data_complex")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--per-shard", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--group-weights", default="0.35,0.25,0.20,0.10,0.10")
    parser.add_argument("--compressed", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.workers < 1 or args.num_shards < 1 or args.per_shard < 1:
        raise ValueError("workers, num-shards and per-shard must be positive")

    runtime = import_runtime(args.runtime_code)
    weights = parse_group_weights(args.group_weights)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("COMPLEX LOCAL MULTI-REPRESENTATION DATASET")
    print("output       :", args.out_dir.resolve())
    print("rows         :", args.num_shards * args.per_shard)
    print("workers      :", args.workers)
    print("compression  :", args.compressed)
    print("group weights:", {runtime.GROUP_NAMES[i]: float(weights[i]) for i in range(5)})
    print("=" * 80)

    started = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                generate_shard,
                str(args.runtime_code.resolve()),
                shard_id,
                args.num_shards,
                args.per_shard,
                str(args.out_dir.resolve()),
                args.seed,
                weights.tolist(),
                args.compressed,
                args.overwrite,
            )
            for shard_id in range(args.num_shards)
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"DONE shard={result['shard_id']:02d} split={result['split']} status={result.get('status', 'generated')}")

    report = validate_dataset(runtime, args.out_dir, args.num_shards)
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "validation": report,
        "shards": sorted(results, key=lambda row: row["shard_id"]),
        "elapsed_seconds": time.time() - started,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print("VALIDATION PASSED")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("elapsed:", time.time() - started)
    print("=" * 80)


if __name__ == "__main__":
    main()
