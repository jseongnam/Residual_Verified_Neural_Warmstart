#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build an extended real-prediction benchmark containing product/composition OOD
families while remaining compatible with the user's frozen interval and local
regression checkpoints.

Important representation split
------------------------------
The frozen global interval model was trained on:
    bias + sum_i coef_i * atom_i(z; p1_i, p2_i)
with 11 atom IDs and at most 6 terms.

A true product/composition equation cannot be encoded exactly in that grammar.
Therefore each complex row stores:

A) Frozen-interval input (proxy)
   bias, n_terms, atom_type, atom_coef, atom_p1, atom_p2
   = normalized degree-5 polynomial projection of the exact base equation.

B) Exact equation specification
   equation_kind=1, complex_family_id, complex_params
   = used by evaluate_global_local_pipeline_extended.py for local Taylor/Padé/
     Fourier/Chebyshev construction, Newton/grid refinement, and residuals.

This allows an honest first OOD stress test without retraining.  Report interval
results as "polynomial-proxy interval encoding"; do not claim that the frozen
Transformer consumed exact product/composition AST tokens.

Modes
-----
1) mixed (default): preserve rows from the existing RealWorld-28 shards and
   append complex rows to every shard.
2) complex-only: generate only product/composition rows.

Default full experiment:
    source 20 shards x 5,000 + complex 20 shards x 5,000
    => 10,000 rows/shard, test split = 20,000 rows.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib.util
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar


MAX_TERMS = 6
MAX_ROOTS = 16
MAX_TARGETS = 16
CENTER_SCALE = 32.0
PROXY_DEGREE = 5

ATOM_POLY = 0
COMPLEX_TEMPLATE_OFFSET = 28


@dataclass
class ComplexSample:
    family_id: int
    group: int
    params: np.ndarray
    injected_root_z: float
    valid_z_lo: float
    valid_z_hi: float
    roots_z: np.ndarray
    proxy_coefficients: np.ndarray
    proxy_rmse: float
    proxy_max_error: float


def import_runtime(path: Path):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("complex_equation_runtime_gen", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import runtime: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def shard_number(path: Path) -> int:
    match = re.search(r"shard[_-]?(\d+)", path.name)
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\d+", path.name)
    return int(numbers[-1]) if numbers else 10**9


def split_for_shard(shard_index: int, num_shards: int) -> str:
    if num_shards == 20:
        if shard_index < 16:
            return "train"
        if shard_index < 18:
            return "val"
        return "test"
    fraction = shard_index / max(1, num_shards)
    if fraction < 0.8:
        return "train"
    if fraction < 0.9:
        return "val"
    return "test"


def discover_source_shards(source_dir: Path, num_shards: int) -> List[Path]:
    files = sorted(source_dir.glob("*_shard_*.npz"), key=shard_number)
    if len(files) != num_shards:
        raise RuntimeError(
            f"Expected {num_shards} source shards in {source_dir}, found {len(files)}"
        )
    return files


def interval_center(values: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5).astype(np.int64)


def deduplicate_sorted(values: Iterable[float], tolerance: float = 1e-7) -> np.ndarray:
    finite = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not finite:
        return np.empty(0, dtype=np.float64)
    output = [finite[0]]
    for value in finite[1:]:
        if abs(value - output[-1]) <= tolerance:
            output[-1] = 0.5 * (output[-1] + value)
        else:
            output.append(value)
    return np.asarray(output, dtype=np.float64)


def find_all_roots(
    runtime,
    family_id: int,
    params: np.ndarray,
    valid_lo: float,
    valid_hi: float,
    injected_root: float,
    grid_points: int,
) -> np.ndarray:
    """Dense sign scan plus near-tangent minimum recovery."""
    grid = np.linspace(valid_lo, valid_hi, grid_points, dtype=np.float64)
    family = np.full(grid.shape[0], family_id, dtype=np.int16)
    tiled_params = np.repeat(params[None, :], grid.shape[0], axis=0)
    values = runtime.evaluate_base(family, tiled_params, grid)

    candidates: List[float] = [float(injected_root)]

    finite = np.isfinite(values)
    finite_pairs = finite[:-1] & finite[1:]

    exact_indices = np.flatnonzero(finite & (values == 0.0))
    candidates.extend(grid[exact_indices].astype(float).tolist())

    sign_change_indices = np.flatnonzero(
        finite_pairs & (np.signbit(values[:-1]) != np.signbit(values[1:]))
    )

    def scalar_function(x_value: float) -> float:
        return float(runtime.evaluate_base(
            np.array([family_id], dtype=np.int16),
            params[None, :],
            np.array([x_value], dtype=np.float64),
        )[0])

    for index in sign_change_indices:
        left_x, right_x = float(grid[index]), float(grid[index + 1])
        try:
            root = brentq(
                scalar_function,
                left_x,
                right_x,
                xtol=1e-13,
                rtol=1e-13,
                maxiter=100,
            )
            candidates.append(float(root))
        except (ValueError, RuntimeError, FloatingPointError):
            pass

    # Recover touching/even roots where no sign change exists.
    absolute_values = np.abs(values)
    scale = max(1.0, float(np.nanmedian(absolute_values[finite]))) if finite.any() else 1.0
    threshold = max(1e-5, 1e-3 * scale)

    local_minimum_mask = (
        finite[1:-1]
        & finite[:-2]
        & finite[2:]
        & (absolute_values[1:-1] <= absolute_values[:-2])
        & (absolute_values[1:-1] <= absolute_values[2:])
        & (absolute_values[1:-1] < threshold)
    )
    local_minimum_indices = np.flatnonzero(local_minimum_mask) + 1

    def objective(x_value: float) -> float:
        residual = scalar_function(x_value)
        return residual * residual if math.isfinite(residual) else 1e300

    for index in local_minimum_indices:
        left_x = float(grid[index - 1])
        right_x = float(grid[index + 1])
        try:
            result = minimize_scalar(
                objective,
                bounds=(left_x, right_x),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 100},
            )
            if result.success and objective(float(result.x)) <= 1e-20:
                candidates.append(float(result.x))
        except (ValueError, RuntimeError, FloatingPointError):
            pass

    roots = deduplicate_sorted(candidates, tolerance=2e-7)

    verified = []
    for root in roots:
        residual = abs(float(runtime.evaluate_base(
            np.array([family_id], dtype=np.int16),
            params[None, :],
            np.array([root], dtype=np.float64),
        )[0]))
        if math.isfinite(residual) and residual <= 1e-10:
            verified.append(root)

    verified_roots = deduplicate_sorted(verified, tolerance=2e-7)
    if verified_roots.size == 0:
        raise RuntimeError(f"No verified roots for complex family {family_id}")

    # Keep roots nearest to the injected operating point if there are >16.
    if verified_roots.size > MAX_ROOTS:
        order = np.argsort(np.abs(verified_roots - injected_root))[:MAX_ROOTS]
        verified_roots = np.sort(verified_roots[order])

    return verified_roots


def fit_polynomial_proxy(
    runtime,
    family_id: int,
    params: np.ndarray,
    valid_lo: float,
    valid_hi: float,
    degree: int = PROXY_DEGREE,
) -> Tuple[np.ndarray, float, float]:
    """Fit a normalized power-basis polynomial used only by interval inference."""
    node_count = 129
    k = np.arange(node_count, dtype=np.float64)
    cheb = np.cos(np.pi * (k + 0.5) / node_count)
    nodes = 0.5 * (valid_lo + valid_hi) + 0.5 * (valid_hi - valid_lo) * cheb

    family = np.full(node_count, family_id, dtype=np.int16)
    params_matrix = np.repeat(params[None, :], node_count, axis=0)
    values = runtime.evaluate_base(family, params_matrix, nodes)

    if not np.all(np.isfinite(values)):
        raise RuntimeError("Non-finite exact values during proxy fit")

    fitted = np.polynomial.Polynomial.fit(
        nodes,
        values,
        deg=degree,
        domain=[valid_lo, valid_hi],
    ).convert(kind=np.polynomial.Polynomial)

    coefficients = np.zeros(degree + 1, dtype=np.float64)
    copied = min(len(fitted.coef), degree + 1)
    coefficients[:copied] = fitted.coef[:copied]

    normalization = max(1e-12, float(np.max(np.abs(coefficients))))
    coefficients /= normalization

    predicted = np.polynomial.polynomial.polyval(nodes, coefficients)
    normalized_truth = values / normalization
    error = predicted - normalized_truth

    rmse = float(np.sqrt(np.mean(error * error)))
    max_error = float(np.max(np.abs(error)))

    if not np.all(np.isfinite(coefficients)):
        raise RuntimeError("Non-finite polynomial proxy coefficients")

    return coefficients, rmse, max_error


def make_complex_sample(
    runtime,
    rng: np.random.Generator,
    family_id: int,
    root_grid_points: int,
) -> ComplexSample:
    for _ in range(100):
        params, injected_root, valid_lo, valid_hi = runtime.sample_family(rng, family_id)
        try:
            roots = find_all_roots(
                runtime,
                family_id,
                params,
                valid_lo,
                valid_hi,
                injected_root,
                root_grid_points,
            )
            proxy, rmse, max_error = fit_polynomial_proxy(
                runtime,
                family_id,
                params,
                valid_lo,
                valid_hi,
            )
            return ComplexSample(
                family_id=family_id,
                group=runtime.FAMILY_BY_ID[family_id].group,
                params=params,
                injected_root_z=injected_root,
                valid_z_lo=valid_lo,
                valid_z_hi=valid_hi,
                roots_z=roots,
                proxy_coefficients=proxy,
                proxy_rmse=rmse,
                proxy_max_error=max_error,
            )
        except (RuntimeError, ValueError, FloatingPointError):
            continue
    raise RuntimeError(f"Could not generate safe complex sample for family {family_id}")


def allocate_payload(row_count: int, param_count: int) -> Dict[str, np.ndarray]:
    payload: Dict[str, np.ndarray] = {
        "bias": np.zeros(row_count, dtype=np.float32),
        "n_terms": np.zeros(row_count, dtype=np.int16),
        "atom_type": np.full((row_count, MAX_TERMS), -1, dtype=np.int16),
        "atom_coef": np.zeros((row_count, MAX_TERMS), dtype=np.float32),
        "atom_p1": np.zeros((row_count, MAX_TERMS), dtype=np.float32),
        "atom_p2": np.zeros((row_count, MAX_TERMS), dtype=np.float32),
        "affine_a": np.ones(row_count, dtype=np.float64),
        "affine_b": np.zeros(row_count, dtype=np.float64),
        "roots_all": np.full((row_count, MAX_ROOTS), np.nan, dtype=np.float64),
        "root_count": np.zeros(row_count, dtype=np.int16),
        "root_nearest": np.full(row_count, np.nan, dtype=np.float64),
        "target_centers": np.zeros((row_count, MAX_TARGETS), dtype=np.int64),
        "target_mask": np.zeros((row_count, MAX_TARGETS), dtype=np.bool_),
        "target_count": np.zeros(row_count, dtype=np.int16),
        "nearest_center": np.zeros(row_count, dtype=np.int64),
        "center_z": np.zeros(row_count, dtype=np.float32),
        "valid_x_lo": np.full(row_count, -np.inf, dtype=np.float64),
        "valid_x_hi": np.full(row_count, np.inf, dtype=np.float64),
        "template_id": np.zeros(row_count, dtype=np.uint16),
        "magnitude_bucket": np.zeros(row_count, dtype=np.uint8),
        "equation_id": np.zeros(row_count, dtype=np.uint64),
        "equation_kind": np.zeros(row_count, dtype=np.uint8),
        "complex_family_id": np.full(row_count, -1, dtype=np.int16),
        "complex_params": np.zeros((row_count, param_count), dtype=np.float64),
        "family_group": np.zeros(row_count, dtype=np.uint8),
        "proxy_fit_rmse": np.zeros(row_count, dtype=np.float32),
        "proxy_fit_max_error": np.zeros(row_count, dtype=np.float32),
        "symbolic_expr": np.full(row_count, b"", dtype="S256"),
    }
    return payload


def copy_old_rows(
    source_path: Path,
    payload: Dict[str, np.ndarray],
    destination_slice: slice,
    old_limit: int,
) -> int:
    with np.load(source_path, allow_pickle=False) as source:
        source_n = len(source["bias"])
        count = source_n if old_limit < 0 else min(source_n, old_limit)
        source_slice = slice(0, count)
        destination_indices = np.arange(destination_slice.start, destination_slice.start + count)

        aliases = {
            "root_nearest": ["root_nearest", "nearest_global_root"],
            "roots_all": ["roots_all", "global_roots_all"],
            "root_count": ["root_count", "global_root_count"],
        }

        for key in (
            "bias", "n_terms", "atom_type", "atom_coef", "atom_p1", "atom_p2",
            "affine_a", "affine_b", "target_centers", "target_mask",
            "valid_x_lo", "valid_x_hi", "template_id", "equation_id",
        ):
            if key not in source:
                raise KeyError(f"{source_path}: missing required source key {key}")
            payload[key][destination_indices] = np.asarray(source[key][source_slice], dtype=payload[key].dtype)

        for target_key, candidates in aliases.items():
            source_key = next((candidate for candidate in candidates if candidate in source), None)
            if source_key is None:
                raise KeyError(f"{source_path}: missing aliases for {target_key}: {candidates}")
            payload[target_key][destination_indices] = np.asarray(source[source_key][source_slice], dtype=payload[target_key].dtype)

        for optional_key in (
            "target_count", "nearest_center", "center_z", "magnitude_bucket", "symbolic_expr",
        ):
            if optional_key in source:
                payload[optional_key][destination_indices] = np.asarray(
                    source[optional_key][source_slice], dtype=payload[optional_key].dtype
                )

        # Fill derived optional fields if the old shard did not store them.
        if "target_count" not in source:
            payload["target_count"][destination_indices] = payload["target_mask"][destination_indices].sum(axis=1)
        if "nearest_center" not in source:
            payload["nearest_center"][destination_indices] = interval_center(payload["root_nearest"][destination_indices])
        if "center_z" not in source:
            payload["center_z"][destination_indices] = np.arcsinh(
                payload["nearest_center"][destination_indices].astype(np.float64) / CENTER_SCALE
            ).astype(np.float32)

        payload["equation_kind"][destination_indices] = 0
        payload["complex_family_id"][destination_indices] = -1
        payload["family_group"][destination_indices] = 0

    return count


def sample_target_global_root(rng: np.random.Generator, domain_min: float, domain_max: float) -> Tuple[float, int]:
    maximum = min(abs(domain_min), abs(domain_max))
    if maximum <= 8:
        return float(rng.uniform(domain_min + 0.5, domain_max - 0.5)), 0

    bucket = int(rng.integers(0, 4))
    sign = -1.0 if rng.random() < 0.5 else 1.0
    if bucket == 0:
        magnitude = rng.uniform(0.0, min(8.0, maximum - 0.5))
    elif bucket == 1:
        magnitude = rng.uniform(min(8.0, maximum * 0.25), min(20.0, maximum - 0.5))
    elif bucket == 2:
        lo = min(20.0, maximum * 0.45)
        hi = min(36.0, maximum - 0.5)
        magnitude = rng.uniform(min(lo, hi - 1e-3), hi)
    else:
        lo = min(36.0, maximum * 0.75)
        hi = maximum - 0.5
        magnitude = rng.uniform(min(lo, hi - 1e-3), hi)
    return float(sign * magnitude), bucket


def store_complex_row(
    runtime,
    payload: Dict[str, np.ndarray],
    row: int,
    sample: ComplexSample,
    rng: np.random.Generator,
    shard_index: int,
    local_index: int,
    domain_min: float,
    domain_max: float,
) -> None:
    target_x, bucket = sample_target_global_root(rng, domain_min, domain_max)
    affine_a = float(rng.uniform(0.35, 1.25))
    affine_b = float(sample.injected_root_z - affine_a * target_x)

    roots_x = (sample.roots_z - affine_b) / affine_a
    domain_mask = (
        np.isfinite(roots_x)
        & (roots_x >= domain_min)
        & (roots_x <= domain_max)
    )
    roots_x = roots_x[domain_mask]

    if roots_x.size == 0 or np.min(np.abs(roots_x - target_x)) > 1e-5:
        roots_x = np.concatenate([roots_x, np.array([target_x], dtype=np.float64)])

    roots_x = deduplicate_sorted(roots_x, tolerance=2e-7)
    roots_x = roots_x[np.argsort(np.abs(roots_x))]
    roots_x = roots_x[:MAX_ROOTS]

    valid_x_1 = (sample.valid_z_lo - affine_b) / affine_a
    valid_x_2 = (sample.valid_z_hi - affine_b) / affine_a
    valid_x_lo = max(domain_min, min(valid_x_1, valid_x_2))
    valid_x_hi = min(domain_max, max(valid_x_1, valid_x_2))

    # Frozen interval model input: normalized degree-5 polynomial proxy.
    coefficients = sample.proxy_coefficients
    payload["bias"][row] = np.float32(coefficients[0])
    payload["n_terms"][row] = PROXY_DEGREE
    for term in range(PROXY_DEGREE):
        degree = term + 1
        payload["atom_type"][row, term] = ATOM_POLY
        payload["atom_coef"][row, term] = np.float32(coefficients[degree])
        payload["atom_p1"][row, term] = np.float32(degree)
        payload["atom_p2"][row, term] = 0.0

    payload["affine_a"][row] = affine_a
    payload["affine_b"][row] = affine_b

    count = len(roots_x)
    payload["roots_all"][row, :count] = roots_x
    payload["root_count"][row] = count
    payload["root_nearest"][row] = roots_x[0]

    centers = interval_center(roots_x)
    ordered_centers: List[int] = []
    seen = set()
    for center in centers:
        center_int = int(center)
        if center_int not in seen:
            seen.add(center_int)
            ordered_centers.append(center_int)
        if len(ordered_centers) >= MAX_TARGETS:
            break

    target_count = len(ordered_centers)
    payload["target_centers"][row, :target_count] = np.asarray(ordered_centers, dtype=np.int64)
    payload["target_mask"][row, :target_count] = True
    payload["target_count"][row] = target_count
    payload["nearest_center"][row] = ordered_centers[0]
    payload["center_z"][row] = np.float32(np.arcsinh(ordered_centers[0] / CENTER_SCALE))

    payload["valid_x_lo"][row] = valid_x_lo
    payload["valid_x_hi"][row] = valid_x_hi
    payload["template_id"][row] = COMPLEX_TEMPLATE_OFFSET + sample.family_id
    payload["magnitude_bucket"][row] = bucket
    payload["equation_id"][row] = np.uint64((1 << 63) | (shard_index << 32) | local_index)

    payload["equation_kind"][row] = 1
    payload["complex_family_id"][row] = sample.family_id
    payload["complex_params"][row] = sample.params
    payload["family_group"][row] = sample.group
    payload["proxy_fit_rmse"][row] = np.float32(sample.proxy_rmse)
    payload["proxy_fit_max_error"][row] = np.float32(sample.proxy_max_error)
    payload["symbolic_expr"][row] = runtime.FAMILY_BY_ID[sample.family_id].symbolic.encode("utf-8")[:256]


def validate_complex_rows(runtime, payload: Dict[str, np.ndarray], domain_min: float, domain_max: float) -> Dict[str, float]:
    complex_rows = payload["equation_kind"] == 1
    indices = np.flatnonzero(complex_rows)
    if indices.size == 0:
        return {"complex_rows": 0}

    maximum_root_residual = 0.0
    for root_slot in range(MAX_ROOTS):
        active = complex_rows & (payload["root_count"] > root_slot)
        if not active.any():
            continue
        roots = payload["roots_all"][active, root_slot]
        values = runtime.evaluate_transformed(
            payload["complex_family_id"][active],
            payload["complex_params"][active],
            payload["affine_a"][active],
            payload["affine_b"][active],
            roots,
        )
        maximum_root_residual = max(maximum_root_residual, float(np.nanmax(np.abs(values))))

    roots = payload["roots_all"][complex_rows]
    counts = payload["root_count"][complex_rows]
    positions = np.arange(MAX_ROOTS)[None, :]
    valid = positions < counts[:, None]
    outside = valid & ((roots < domain_min) | (roots > domain_max))

    return {
        "complex_rows": int(indices.size),
        "maximum_stored_root_residual": maximum_root_residual,
        "outside_root_count": int(outside.sum()),
        "proxy_rmse_mean": float(payload["proxy_fit_rmse"][complex_rows].mean()),
        "proxy_rmse_p90": float(np.percentile(payload["proxy_fit_rmse"][complex_rows], 90)),
        "proxy_max_error_p90": float(np.percentile(payload["proxy_fit_max_error"][complex_rows], 90)),
    }


def atomic_save_npz(path: Path, payload: Dict[str, np.ndarray], compressed: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    if compressed:
        np.savez_compressed(temporary, **payload)
    else:
        np.savez(temporary, **payload)
    os.replace(temporary, path)


def generate_one_shard(job: Tuple) -> Dict:
    (
        runtime_path,
        source_path_text,
        output_dir_text,
        shard_index,
        num_shards,
        old_rows_per_shard,
        complex_per_shard,
        seed,
        domain_min,
        domain_max,
        root_grid_points,
        compressed,
        overwrite,
    ) = job

    runtime = import_runtime(Path(runtime_path))
    source_path = Path(source_path_text) if source_path_text else None
    output_dir = Path(output_dir_text)
    split = split_for_shard(shard_index, num_shards)

    if source_path is not None:
        with np.load(source_path, allow_pickle=False) as source:
            source_n = len(source["bias"])
        old_count = source_n if old_rows_per_shard < 0 else min(source_n, old_rows_per_shard)
    else:
        old_count = 0

    row_count = old_count + complex_per_shard
    output_path = output_dir / f"{split}_shard_{shard_index:02d}_{row_count:06d}.npz"

    if output_path.exists() and not overwrite:
        return {"file": str(output_path), "skipped": True, "rows": row_count, "split": split}

    payload = allocate_payload(row_count, runtime.PARAM_COUNT)

    if source_path is not None and old_count > 0:
        copied = copy_old_rows(
            source_path,
            payload,
            slice(0, old_count),
            old_rows_per_shard,
        )
        if copied != old_count:
            raise RuntimeError(f"Copied {copied}, expected {old_count}")

    rng = np.random.default_rng(seed + shard_index * 1_000_003)
    family_count = len(runtime.FAMILIES)
    family_ids = (np.arange(complex_per_shard, dtype=np.int64) + shard_index * complex_per_shard) % family_count
    rng.shuffle(family_ids)

    for local_index, family_id in enumerate(family_ids):
        sample = make_complex_sample(runtime, rng, int(family_id), root_grid_points)
        store_complex_row(
            runtime,
            payload,
            old_count + local_index,
            sample,
            rng,
            shard_index,
            local_index,
            domain_min,
            domain_max,
        )

    # Aliases expected by both the original and fixed trainers/evaluators.
    payload["global_roots_all"] = payload["roots_all"]
    payload["global_root_count"] = payload["root_count"]
    payload["nearest_global_root"] = payload["root_nearest"]

    validation = validate_complex_rows(runtime, payload, domain_min, domain_max)
    if validation.get("outside_root_count", 0) != 0:
        raise RuntimeError(f"Stored root outside output domain: {validation}")
    if validation.get("maximum_stored_root_residual", 0.0) > 1e-9:
        raise RuntimeError(f"Stored root residual too high: {validation}")

    atomic_save_npz(output_path, payload, compressed)

    family_counts = {
        runtime.FAMILY_BY_ID[int(fid)].key: int(
            np.sum(payload["complex_family_id"] == int(fid))
        )
        for fid in range(family_count)
    }

    return {
        "file": str(output_path),
        "split": split,
        "rows": row_count,
        "old_rows": old_count,
        "complex_rows": complex_per_shard,
        "family_counts": family_counts,
        "validation": validation,
    }


def parse_args() -> argparse.Namespace:
    project = Path("/root/project/dataset/math_agent_0731")
    parser = argparse.ArgumentParser(description="Generate mixed RealWorld-28 + product/composition OOD benchmark.")
    parser.add_argument("--runtime-code", type=Path, default=project / "predict" / "complex_equation_runtime.py")
    parser.add_argument("--source-dir", type=Path, default=project / "realworld_equation_data_r48")
    parser.add_argument("--out-dir", type=Path, default=project / "realworld_equation_data_r48_extended")
    parser.add_argument("--complex-only", action="store_true")
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--old-rows-per-shard", type=int, default=-1, help="-1 keeps every source row.")
    parser.add_argument("--complex-per-shard", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--domain-min", type=float, default=-48.0)
    parser.add_argument("--domain-max", type=float, default=48.0)
    parser.add_argument("--root-grid-points", type=int, default=513)
    parser.add_argument("--compressed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_dataset_directory(runtime, out_dir: Path, num_shards: int) -> Dict:
    files = sorted(out_dir.glob("*_shard_*.npz"), key=shard_number)
    if len(files) != num_shards:
        raise RuntimeError(f"Expected {num_shards} output shards, found {len(files)}")

    total = 0
    complex_total = 0
    template_counts: Dict[int, int] = {}
    split_counts = {"train": 0, "val": 0, "test": 0}
    max_root_residual = 0.0

    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {
                "bias", "n_terms", "atom_type", "atom_coef", "atom_p1", "atom_p2",
                "affine_a", "affine_b", "roots_all", "root_count", "root_nearest",
                "target_centers", "target_mask", "valid_x_lo", "valid_x_hi",
                "template_id", "equation_id", "equation_kind", "complex_family_id",
                "complex_params", "family_group", "proxy_fit_rmse",
            }
            missing = sorted(required - set(data.files))
            if missing:
                raise KeyError(f"{path}: missing {missing}")

            n = len(data["bias"])
            total += n
            kind = np.asarray(data["equation_kind"])
            complex_total += int((kind == 1).sum())
            for template in np.unique(data["template_id"]):
                template_counts[int(template)] = template_counts.get(int(template), 0) + int(
                    (data["template_id"] == template).sum()
                )

            split = path.name.split("_", 1)[0]
            split_counts[split] += n

            rows = kind == 1
            if rows.any():
                nearest = np.asarray(data["root_nearest"])[rows]
                residual = runtime.evaluate_transformed(
                    np.asarray(data["complex_family_id"])[rows],
                    np.asarray(data["complex_params"])[rows],
                    np.asarray(data["affine_a"])[rows],
                    np.asarray(data["affine_b"])[rows],
                    nearest,
                )
                max_root_residual = max(max_root_residual, float(np.max(np.abs(residual))))

    return {
        "shards": len(files),
        "total_rows": total,
        "complex_rows": complex_total,
        "original_rows": total - complex_total,
        "split_rows": split_counts,
        "template_counts": {str(key): value for key, value in sorted(template_counts.items())},
        "maximum_nearest_root_residual_complex": max_root_residual,
    }


def main() -> None:
    args = parse_args()
    if args.domain_min >= args.domain_max:
        raise ValueError("domain-min must be smaller than domain-max")
    if args.complex_per_shard <= 0:
        raise ValueError("complex-per-shard must be positive")

    runtime = import_runtime(args.runtime_code)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.complex_only:
        source_files: List[Optional[Path]] = [None] * args.num_shards
    else:
        source_files = discover_source_shards(args.source_dir, args.num_shards)

    jobs = []
    for shard_index in range(args.num_shards):
        source_path = source_files[shard_index]
        jobs.append((
            str(args.runtime_code.resolve()),
            "" if source_path is None else str(source_path.resolve()),
            str(args.out_dir.resolve()),
            shard_index,
            args.num_shards,
            0 if args.complex_only else args.old_rows_per_shard,
            args.complex_per_shard,
            args.seed,
            args.domain_min,
            args.domain_max,
            args.root_grid_points,
            args.compressed,
            args.overwrite,
        ))

    print("=" * 80)
    print("EXTENDED REAL-PREDICT DATASET")
    print("source         =", None if args.complex_only else args.source_dir)
    print("output         =", args.out_dir)
    print("num shards     =", args.num_shards)
    print("complex/shard  =", args.complex_per_shard)
    print("old rows limit =", 0 if args.complex_only else args.old_rows_per_shard)
    print("domain         =", (args.domain_min, args.domain_max))
    print("families       =", len(runtime.FAMILIES))
    print("proxy          = normalized polynomial degree", PROXY_DEGREE)
    print("=" * 80)

    started = time.time()
    results = []
    with cf.ProcessPoolExecutor(max_workers=min(args.workers, args.num_shards)) as executor:
        futures = [executor.submit(generate_one_shard, job) for job in jobs]
        for future in cf.as_completed(futures):
            result = future.result()
            results.append(result)
            print("[OK]", result["file"], "rows=", result["rows"], flush=True)

    validation = validate_dataset_directory(runtime, args.out_dir, args.num_shards)
    manifest = {
        "schema": "realworld_global_interval_product_composition_v2",
        "created_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "source_dir": None if args.complex_only else str(args.source_dir),
        "out_dir": str(args.out_dir),
        "domain": [args.domain_min, args.domain_max],
        "num_shards": args.num_shards,
        "old_rows_per_shard": 0 if args.complex_only else args.old_rows_per_shard,
        "complex_per_shard": args.complex_per_shard,
        "proxy_interval_encoding": {
            "type": "normalized_degree_5_power_polynomial",
            "purpose": "frozen global interval checkpoint compatibility only",
            "exact_for_residual_and_local_representations": False,
        },
        "exact_equation_encoding": {
            "equation_kind": 1,
            "family_id_key": "complex_family_id",
            "parameter_key": "complex_params",
            "runtime_code": str(args.runtime_code),
        },
        "complex_template_offset": COMPLEX_TEMPLATE_OFFSET,
        "complex_families": runtime.family_manifest(),
        "shards": sorted(results, key=lambda item: shard_number(Path(item["file"]))),
        "validation": validation,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print("VALIDATION PASSED")
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    print("manifest =", args.out_dir / "manifest.json")
    print("=" * 80)


if __name__ == "__main__":
    main()