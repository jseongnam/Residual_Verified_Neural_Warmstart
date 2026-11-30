#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Drop-in evaluator for the retrained product/composition root-prediction system.

It combines:
  1. Exact prefix-program global interval Transformer
  2. Newly trained Taylor / Pade / Fourier / Chebyshev local regressors
  3. Exact-equation residual evaluation and numerical refinement
  4. Existing evaluate_global_local_pipeline.py reporting
  5. Existing agent_cascade_root_recovery.py API

Supported evaluation data
-------------------------
A) Earlier mixed real-prediction dataset:
   realworld_equation_data_r48_extended
   - additive rows: bias + sum coefficient * atom
   - complex rows: equation_kind=1, complex_family_id, complex_params

B) Native prefix-program datasets:
   - program_op, program_value, program_node_count
   - affine_a, affine_b

For dataset A, this wrapper converts each exact additive/complex equation into
an exact prefix program for the new interval model. Local features, refinement,
and residual validation continue to use the original exact equations.

Required server files
---------------------
  predict/evaluate_global_local_pipeline.py
  predict/complex_equation_runtime.py
  complex_training/expression_program.py
  complex_training/train_global_interval_program.py
  regression_model/code/train_root.py

The public API intentionally matches evaluate_global_local_pipeline.py:
  load_test_data
  subset_spec
  predict_intervals
  evaluate_local_checkpoint
  minimum_distance_to_any_root
"""

from __future__ import annotations

import importlib.util
import functools
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.fft import dct


PACKAGED_CORE = Path(__file__).resolve().parent

PROJECT = Path(
    os.environ.get(
        "PROJECT_ROOT",
        "/root/project/dataset/math_agent_0731",
    )
).expanduser().resolve()

BASE_EVALUATOR = Path(
    os.environ.get(
        "BASE_EVALUATOR",
        str(PACKAGED_CORE / "evaluate_global_local_pipeline.py"),
    )
).expanduser().resolve()

EXPRESSION_RUNTIME = Path(
    os.environ.get(
        "EXPRESSION_RUNTIME",
        str(PACKAGED_CORE / "expression_program.py"),
    )
).expanduser().resolve()

COMPLEX_RUNTIME = Path(
    os.environ.get(
        "COMPLEX_RUNTIME",
        str(PACKAGED_CORE / "complex_equation_runtime.py"),
    )
).expanduser().resolve()


# Old additive atom IDs.
ATOM_POLY = 0
ATOM_SIN = 1
ATOM_COS = 2
ATOM_EXP = 3
ATOM_LOG1P = 4
ATOM_INV_LINEAR = 5
ATOM_INV_QUAD = 6
ATOM_SINH = 7
ATOM_COSH = 8
ATOM_ATAN = 9
ATOM_SQRT1P = 10

MAX_TERMS = 6
DEFAULT_MAX_ROOTS = 16
DEFAULT_MAX_TARGETS = 16

SOURCE_ADDITIVE = 0
SOURCE_COMPLEX_FAMILY = 1
SOURCE_NATIVE_PROGRAM = 2


def import_path(path: Path, name: str):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    specification = importlib.util.spec_from_file_location(name, str(path))
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Could not import {path}")

    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


base = import_path(BASE_EVALUATOR, "base_program_global_local_evaluator")
expr = import_path(EXPRESSION_RUNTIME, "expression_program_eval_runtime")
complex_runtime = import_path(COMPLEX_RUNTIME, "complex_family_eval_runtime")

_original_evaluate_equation = base.evaluate_equation
_original_evaluate_derivative = base.evaluate_derivative


def object_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def interval_center(values: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5).astype(np.int64)


def deduplicate_centers_from_roots(
    roots: np.ndarray,
    root_count: np.ndarray,
    maximum_targets: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(root_count)
    centers = np.zeros((n, maximum_targets), dtype=np.int64)
    mask = np.zeros((n, maximum_targets), dtype=bool)

    for row in range(n):
        count = int(root_count[row])
        valid_roots = np.asarray(roots[row, :count], dtype=np.float64)
        valid_roots = valid_roots[np.isfinite(valid_roots)]
        if valid_roots.size == 0:
            continue

        ordered_roots = valid_roots[np.argsort(np.abs(valid_roots))]
        unique: List[int] = []
        seen = set()

        for center in interval_center(ordered_roots).tolist():
            center = int(center)
            if center not in seen:
                seen.add(center)
                unique.append(center)
            if len(unique) >= maximum_targets:
                break

        centers[row, : len(unique)] = unique
        mask[row, : len(unique)] = True

    return centers, mask


# ---------------------------------------------------------------------------
# Prefix-program construction for the earlier real-prediction dataset
# ---------------------------------------------------------------------------


def power_node(node, degree: int):
    degree = int(degree)
    if degree < 0:
        raise ValueError(degree)
    if degree == 0:
        return expr.const(1.0)
    if degree == 1:
        return node
    if degree == 2:
        return expr.unary(expr.OP_SQUARE, node)
    if degree == 3:
        return expr.unary(expr.OP_CUBE, node)

    result = node
    for _ in range(degree - 1):
        result = expr.mul(result, node)
    return result


def affine_node(a: float, b: float = 0.0):
    return expr.add(
        expr.scale(float(a), expr.var()),
        expr.const(float(b)),
    )


def subtract_constant(node, value: float):
    return expr.add(node, expr.const(-float(value)))


def additive_row_to_node(
    bias: float,
    n_terms: int,
    atom_type: np.ndarray,
    atom_coef: np.ndarray,
    atom_p1: np.ndarray,
    atom_p2: np.ndarray,
):
    terms = [expr.const(float(bias))]
    x = expr.var()

    for column in range(int(n_terms)):
        atom = int(atom_type[column])
        coefficient = float(atom_coef[column])
        p1 = float(atom_p1[column])
        p2 = float(atom_p2[column])

        if atom == ATOM_POLY:
            core = power_node(x, int(round(p1)))
        elif atom == ATOM_SIN:
            core = expr.unary(expr.OP_SIN, affine_node(p1, p2))
        elif atom == ATOM_COS:
            core = expr.unary(expr.OP_COS, affine_node(p1, p2))
        elif atom == ATOM_EXP:
            core = expr.unary(expr.OP_EXP, affine_node(p1, 0.0))
        elif atom == ATOM_LOG1P:
            core = expr.unary(expr.OP_LOG1P, affine_node(p1, 0.0))
        elif atom == ATOM_INV_LINEAR:
            core = expr.unary(expr.OP_RECIP, affine_node(p1, 1.0))
        elif atom == ATOM_INV_QUAD:
            denominator = expr.add(
                expr.const(1.0),
                expr.scale(p1, power_node(x, 2)),
            )
            core = expr.unary(expr.OP_RECIP, denominator)
        elif atom == ATOM_SINH:
            core = expr.unary(expr.OP_SINH, affine_node(p1, 0.0))
        elif atom == ATOM_COSH:
            core = expr.unary(expr.OP_COSH, affine_node(p1, 0.0))
        elif atom == ATOM_ATAN:
            core = expr.unary(expr.OP_ATAN, affine_node(p1, 0.0))
        elif atom == ATOM_SQRT1P:
            core = expr.unary(expr.OP_SQRT, affine_node(p1, 1.0))
        else:
            raise ValueError(f"Unsupported additive atom ID: {atom}")

        terms.append(expr.scale(coefficient, core))

    return expr.sum_nodes(terms)


def complex_family_to_node(family_id: int, params: np.ndarray):
    """Convert complex_equation_runtime family 0..19 to an exact base AST."""
    p = np.asarray(params, dtype=np.float64)
    x = expr.var()

    def exp_node(node):
        return expr.unary(expr.OP_EXP, node)

    def sin_node(node):
        return expr.unary(expr.OP_SIN, node)

    def cos_node(node):
        return expr.unary(expr.OP_COS, node)

    def tanh_node(node):
        return expr.unary(expr.OP_TANH, node)

    def cosh_node(node):
        return expr.unary(expr.OP_COSH, node)

    fid = int(family_id)

    if fid == 0:
        A, alpha, omega, phi, target = p[:5]
        node = expr.scale(
            A,
            expr.mul(
                exp_node(expr.scale(-alpha, x)),
                cos_node(affine_node(omega, phi)),
            ),
        )
        return subtract_constant(node, target)

    if fid == 1:
        A, alpha, omega, phi, target = p[:5]
        node = expr.scale(
            A,
            expr.mul(
                exp_node(expr.scale(-alpha, x)),
                sin_node(affine_node(omega, phi)),
            ),
        )
        return subtract_constant(node, target)

    if fid == 2:
        A, B, alpha, w1, w2, p1, p2, target = p[:8]
        damped = expr.scale(
            A,
            expr.mul(
                exp_node(expr.scale(-alpha, x)),
                cos_node(affine_node(w1, p1)),
            ),
        )
        second = expr.scale(B, cos_node(affine_node(w2, p2)))
        return subtract_constant(expr.add(damped, second), target)

    if fid == 3:
        offset, B, alpha, m, target = p[:5]
        product = expr.scale(
            B,
            expr.mul(
                exp_node(expr.scale(-alpha, x)),
                cosh_node(expr.scale(m, x)),
            ),
        )
        return subtract_constant(expr.add(expr.const(offset), product), target)

    if fid == 4:
        k, A, beta, phi, target = p[:5]
        node = expr.add(
            expr.scale(k, x),
            expr.scale(A, tanh_node(affine_node(beta, phi))),
        )
        return subtract_constant(node, target)

    if fid == 5:
        A, beta, phi, target = p[:4]
        return subtract_constant(
            expr.scale(A, tanh_node(affine_node(beta, phi))),
            target,
        )

    if fid == 6:
        A, energy, q, target = p[:4]
        reciprocal = expr.unary(expr.OP_RECIP, expr.add(expr.const(q), x))
        node = expr.scale(A, exp_node(expr.scale(-energy, reciprocal)))
        return subtract_constant(node, target)

    if fid == 7:
        A, beta, omega, phi, target = p[:5]
        inner = expr.scale(beta, sin_node(affine_node(omega, phi)))
        return subtract_constant(expr.scale(A, exp_node(inner)), target)

    if fid == 8:
        A, beta, gamma, phi, target = p[:5]
        inner_exp = exp_node(expr.scale(gamma, x))
        inner = expr.add(expr.scale(beta, inner_exp), expr.const(phi))
        return subtract_constant(expr.scale(A, sin_node(inner)), target)

    if fid == 9:
        A, beta, q, phi, target = p[:5]
        cubic = expr.add(x, expr.scale(q, power_node(x, 3)))
        inner = expr.add(expr.scale(beta, cubic), expr.const(phi))
        return subtract_constant(expr.scale(A, tanh_node(inner)), target)

    if fid == 10:
        A, beta, phi, target = p[:4]
        softplus = expr.unary(expr.OP_SOFTPLUS, affine_node(beta, phi))
        return subtract_constant(expr.scale(A, softplus), target)

    if fid == 11:
        A, omega, gamma, phi, target = p[:5]
        root = expr.unary(expr.OP_SQRT, affine_node(gamma, 1.0))
        inner = expr.add(expr.scale(omega, root), expr.const(phi))
        return subtract_constant(expr.scale(A, cos_node(inner)), target)

    if fid == 12:
        A, beta, omega, phi, target = p[:5]
        inner = expr.scale(beta, sin_node(affine_node(omega, phi)))
        return subtract_constant(expr.scale(A, tanh_node(inner)), target)

    if fid == 13:
        A, beta, gamma, phi, target = p[:5]
        inner = expr.add(
            expr.scale(beta, tanh_node(expr.scale(gamma, x))),
            expr.const(phi),
        )
        return subtract_constant(expr.scale(A, sin_node(inner)), target)

    if fid == 14:
        A, alpha, beta, target = p[:4]
        denominator = expr.add(
            expr.const(1.0),
            expr.scale(beta, power_node(x, 2)),
        )
        node = expr.scale(
            A,
            expr.mul(
                exp_node(expr.scale(-alpha, x)),
                expr.unary(expr.OP_RECIP, denominator),
            ),
        )
        return subtract_constant(node, target)

    if fid == 15:
        k, A, alpha, omega, phi, target = p[:6]
        damped = expr.scale(
            A,
            expr.mul(
                exp_node(expr.scale(-alpha, x)),
                sin_node(affine_node(omega, phi)),
            ),
        )
        return subtract_constant(expr.add(expr.scale(k, x), damped), target)

    if fid == 16:
        A, alpha, gamma, target = p[:4]
        root = expr.unary(expr.OP_SQRT, affine_node(gamma, 1.0))
        node = expr.scale(
            A,
            expr.mul(root, exp_node(expr.scale(-alpha, x))),
        )
        return subtract_constant(node, target)

    if fid == 17:
        A, energy, beta, target = p[:4]
        denominator = expr.add(
            expr.const(1.0),
            expr.scale(beta, power_node(x, 2)),
        )
        reciprocal = expr.unary(expr.OP_RECIP, denominator)
        node = expr.scale(A, exp_node(expr.scale(-energy, reciprocal)))
        return subtract_constant(node, target)

    if fid == 18:
        A, q, omega, phi, target = p[:5]
        polynomial = expr.add(x, expr.scale(q, power_node(x, 2)))
        node = expr.scale(
            A,
            expr.mul(polynomial, cos_node(affine_node(omega, phi))),
        )
        return subtract_constant(node, target)

    if fid == 19:
        A, alpha, beta, phi, target = p[:5]
        node = expr.scale(
            A,
            expr.mul(
                exp_node(expr.scale(-alpha, x)),
                tanh_node(affine_node(beta, phi)),
            ),
        )
        return subtract_constant(node, target)

    raise ValueError(f"Unknown complex family ID: {fid}")


def encode_node(node, maximum_nodes: int) -> Tuple[np.ndarray, np.ndarray, int]:
    program_op, program_value, count = expr.encode_prefix(
        node,
        max_nodes=maximum_nodes,
    )
    expr.validate_program(program_op, count)
    return (
        np.asarray(program_op, dtype=np.uint8),
        np.asarray(program_value, dtype=np.float32),
        int(count),
    )


def adapt_program_width(
    program_op: np.ndarray,
    program_value: np.ndarray,
    program_node_count: np.ndarray,
    maximum_nodes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(program_node_count)
    output_op = np.zeros((n, maximum_nodes), dtype=np.uint8)
    output_value = np.zeros((n, maximum_nodes), dtype=np.float32)

    for row in range(n):
        count = int(program_node_count[row])
        if count > maximum_nodes:
            raise ValueError(
                f"Program row {row} uses {count} nodes, "
                f"checkpoint supports {maximum_nodes}."
            )
        output_op[row, :count] = np.asarray(program_op[row, :count], dtype=np.uint8)
        output_value[row, :count] = np.asarray(program_value[row, :count], dtype=np.float32)

    return output_op, output_value, np.asarray(program_node_count, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def _row_count(data: np.lib.npyio.NpzFile) -> int:
    for key in (
        "root_count",
        "bias",
        "program_node_count",
        "equation_id",
    ):
        if key in data:
            return int(len(data[key]))
    raise KeyError("Could not determine row count")


def _array_or_default(
    data: np.lib.npyio.NpzFile,
    key: str,
    default: np.ndarray,
) -> np.ndarray:
    if key in data:
        return np.asarray(data[key])
    return default


def load_test_data(files: List[str], max_samples: int = 0) -> Dict[str, np.ndarray]:
    parts: Dict[str, List[np.ndarray]] = {}

    def append(key: str, value: np.ndarray) -> None:
        parts.setdefault(key, []).append(np.asarray(value))

    max_program_nodes = int(expr.MAX_PROGRAM_NODES)

    for file_index, file in enumerate(files):
        with np.load(file, allow_pickle=False) as data:
            n = _row_count(data)

            roots_all = np.asarray(data["roots_all"], dtype=np.float64)
            root_count = np.asarray(data["root_count"], dtype=np.uint8)
            maximum_roots = roots_all.shape[1]

            if "root_nearest" in data:
                root_nearest = np.asarray(data["root_nearest"], dtype=np.float64)
            elif "nearest_global_root" in data:
                root_nearest = np.asarray(data["nearest_global_root"], dtype=np.float64)
            else:
                root_nearest = np.zeros(n, dtype=np.float64)
                for row in range(n):
                    count = int(root_count[row])
                    values = roots_all[row, :count]
                    root_nearest[row] = values[np.argmin(np.abs(values))]

            if "target_centers" in data and "target_mask" in data:
                target_centers = np.asarray(data["target_centers"], dtype=np.int64)
                target_mask = np.asarray(data["target_mask"], dtype=bool)
            else:
                target_centers, target_mask = deduplicate_centers_from_roots(
                    roots_all,
                    root_count,
                    min(DEFAULT_MAX_TARGETS, maximum_roots),
                )

            bias = _array_or_default(
                data,
                "bias",
                np.zeros(n, dtype=np.float64),
            ).astype(np.float64)
            n_terms = _array_or_default(
                data,
                "n_terms",
                np.zeros(n, dtype=np.uint8),
            ).astype(np.uint8)
            atom_type = _array_or_default(
                data,
                "atom_type",
                np.full((n, MAX_TERMS), 255, dtype=np.uint8),
            )
            atom_coef = _array_or_default(
                data,
                "atom_coef",
                np.zeros((n, MAX_TERMS), dtype=np.float32),
            ).astype(np.float32)
            atom_p1 = _array_or_default(
                data,
                "atom_p1",
                np.zeros((n, MAX_TERMS), dtype=np.float32),
            ).astype(np.float32)
            atom_p2 = _array_or_default(
                data,
                "atom_p2",
                np.zeros((n, MAX_TERMS), dtype=np.float32),
            ).astype(np.float32)

            affine_a = _array_or_default(
                data,
                "affine_a",
                np.ones(n, dtype=np.float32),
            ).astype(np.float32)
            affine_b = _array_or_default(
                data,
                "affine_b",
                np.zeros(n, dtype=np.float32),
            ).astype(np.float32)
            # Gauge-randomized shards may expose a different but equivalent
            # symbolic coordinate system to the model while retaining the
            # original float64 equation coefficients for numerical solving.
            model_affine_a = _array_or_default(data, "model_affine_a", affine_a).astype(np.float32)
            model_affine_b = _array_or_default(data, "model_affine_b", affine_b).astype(np.float32)
            affine_a = _array_or_default(data, "numerical_affine_a", affine_a).astype(np.float32)
            affine_b = _array_or_default(data, "numerical_affine_b", affine_b).astype(np.float32)

            valid_x_lo = _array_or_default(
                data,
                "valid_x_lo",
                np.full(n, -np.inf, dtype=np.float64),
            ).astype(np.float64)
            valid_x_hi = _array_or_default(
                data,
                "valid_x_hi",
                np.full(n, np.inf, dtype=np.float64),
            ).astype(np.float64)

            template_id = _array_or_default(
                data,
                "template_id",
                _array_or_default(
                    data,
                    "structure_id",
                    np.zeros(n, dtype=np.int16),
                ),
            ).astype(np.int32)

            equation_id = _array_or_default(
                data,
                "equation_id",
                np.arange(n, dtype=np.int64) + file_index * 10_000_000,
            ).astype(np.int64)

            equation_kind = _array_or_default(
                data,
                "equation_kind",
                np.zeros(n, dtype=np.uint8),
            ).astype(np.uint8)

            complex_family_id = _array_or_default(
                data,
                "complex_family_id",
                np.full(n, -1, dtype=np.int16),
            ).astype(np.int16)

            complex_params = _array_or_default(
                data,
                "complex_params",
                np.zeros((n, complex_runtime.PARAM_COUNT), dtype=np.float64),
            ).astype(np.float64)

            family_group = _array_or_default(
                data,
                "family_group",
                _array_or_default(
                    data,
                    "structure_group",
                    np.zeros(n, dtype=np.uint8),
                ),
            ).astype(np.uint8)

            native_program = (
                "program_op" in data
                and "program_value" in data
                and "program_node_count" in data
            )

            if native_program:
                source_kind = np.full(n, SOURCE_NATIVE_PROGRAM, dtype=np.uint8)
                program_op, program_value, program_node_count = adapt_program_width(
                    np.asarray(data["program_op"]),
                    np.asarray(data["program_value"]),
                    np.asarray(data["program_node_count"]),
                    max_program_nodes,
                )
            else:
                source_kind = np.where(
                    equation_kind == 1,
                    SOURCE_COMPLEX_FAMILY,
                    SOURCE_ADDITIVE,
                ).astype(np.uint8)

                program_op = np.zeros((n, max_program_nodes), dtype=np.uint8)
                program_value = np.zeros((n, max_program_nodes), dtype=np.float32)
                program_node_count = np.zeros(n, dtype=np.uint8)

                for row in range(n):
                    if source_kind[row] == SOURCE_COMPLEX_FAMILY:
                        node = complex_family_to_node(
                            int(complex_family_id[row]),
                            complex_params[row],
                        )
                    else:
                        node = additive_row_to_node(
                            float(bias[row]),
                            int(n_terms[row]),
                            atom_type[row],
                            atom_coef[row],
                            atom_p1[row],
                            atom_p2[row],
                        )

                    encoded_op, encoded_value, encoded_count = encode_node(
                        node,
                        max_program_nodes,
                    )
                    program_op[row] = encoded_op
                    program_value[row] = encoded_value
                    program_node_count[row] = encoded_count

            append("bias", bias)
            append("n_terms", n_terms)
            append("atom_type", atom_type)
            append("atom_coef", atom_coef)
            append("atom_p1", atom_p1)
            append("atom_p2", atom_p2)
            append("affine_a", affine_a)
            append("affine_b", affine_b)
            append("model_affine_a", model_affine_a)
            append("model_affine_b", model_affine_b)
            append("roots_all", roots_all)
            append("root_count", root_count)
            append("root_nearest", root_nearest)
            append("target_centers", target_centers)
            append("target_mask", target_mask)
            append("valid_x_lo", valid_x_lo)
            append("valid_x_hi", valid_x_hi)
            append("template_id", template_id)
            append("equation_id", equation_id)
            append("equation_kind", equation_kind)
            append("complex_family_id", complex_family_id)
            append("complex_params", complex_params)
            append("family_group", family_group)
            append("program_source_kind", source_kind)
            append("program_op", program_op)
            append("program_value", program_value)
            append("program_node_count", program_node_count)

    combined = {
        key: np.concatenate(values, axis=0)
        for key, values in parts.items()
    }

    if max_samples > 0:
        combined = {
            key: value[:max_samples]
            for key, value in combined.items()
        }

    return combined


# ---------------------------------------------------------------------------
# Exact equation evaluation
# ---------------------------------------------------------------------------


def _evaluate_native_program_rows(
    specification: Dict[str, np.ndarray],
    x: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    selected_indices = np.flatnonzero(rows)
    selected_x = x[rows]
    output = np.empty_like(selected_x, dtype=np.float64)

    affine_a = np.asarray(specification["affine_a"], dtype=np.float64)[rows]
    affine_b = np.asarray(specification["affine_b"], dtype=np.float64)[rows]
    program_op = np.asarray(specification["program_op"])[rows]
    program_value = np.asarray(specification["program_value"])[rows]

    for local_row, _ in enumerate(selected_indices):
        z = affine_a[local_row] * selected_x[local_row] + affine_b[local_row]
        output[local_row] = expr.evaluate_prefix(
            program_op[local_row],
            program_value[local_row],
            z,
        )

    return output


def evaluate_equation(
    specification: Dict[str, np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    result = np.asarray(
        _original_evaluate_equation(specification, x),
        dtype=np.float64,
    ).copy()

    source = np.asarray(
        specification.get(
            "program_source_kind",
            np.zeros(len(x), dtype=np.uint8),
        )
    )

    complex_rows = source == SOURCE_COMPLEX_FAMILY
    if complex_rows.any():
        result[complex_rows] = complex_runtime.evaluate_transformed(
            np.asarray(specification["complex_family_id"])[complex_rows],
            np.asarray(specification["complex_params"])[complex_rows],
            np.asarray(specification["affine_a"])[complex_rows],
            np.asarray(specification["affine_b"])[complex_rows],
            x[complex_rows],
        )

    native_rows = source == SOURCE_NATIVE_PROGRAM
    if native_rows.any():
        result[native_rows] = _evaluate_native_program_rows(
            specification,
            x,
            native_rows,
        )

    return result


def evaluate_derivative(
    specification: Dict[str, np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    result = np.asarray(
        _original_evaluate_derivative(specification, x),
        dtype=np.float64,
    ).copy()

    source = np.asarray(
        specification.get(
            "program_source_kind",
            np.zeros(len(x), dtype=np.uint8),
        )
    )

    complex_rows = source == SOURCE_COMPLEX_FAMILY
    if complex_rows.any():
        result[complex_rows] = complex_runtime.derivative_transformed(
            np.asarray(specification["complex_family_id"])[complex_rows],
            np.asarray(specification["complex_params"])[complex_rows],
            np.asarray(specification["affine_a"])[complex_rows],
            np.asarray(specification["affine_b"])[complex_rows],
            x[complex_rows],
        )

    native_rows = source == SOURCE_NATIVE_PROGRAM
    if native_rows.any():
        selected = x[native_rows]
        lower = np.asarray(specification["valid_x_lo"], dtype=np.float64)[native_rows]
        upper = np.asarray(specification["valid_x_hi"], dtype=np.float64)[native_rows]

        step = 1e-5 * (1.0 + np.abs(selected))
        x_plus = np.minimum(selected + step, upper)
        x_minus = np.maximum(selected - step, lower)

        subset = {
            key: np.asarray(value)[native_rows]
            for key, value in specification.items()
        }

        f_plus = evaluate_equation(subset, x_plus)
        f_minus = evaluate_equation(subset, x_minus)
        denominator = x_plus - x_minus

        with np.errstate(divide="ignore", invalid="ignore"):
            derivative = (f_plus - f_minus) / denominator

        derivative = np.where(
            np.isfinite(derivative) & (np.abs(denominator) > 1e-15),
            derivative,
            np.nan,
        )
        result[native_rows] = derivative

    return result



# ---------------------------------------------------------------------------
# Training-consistent local representations
# ---------------------------------------------------------------------------

# The complex regression dataset was generated with fixed 128-point Fourier
# samples and fixed 128-point Chebyshev-Gauss samples.  Reproduce that exact
# projection here, rather than the variable-grid approximation in the older
# evaluator.  This is important for checkpoint/input consistency.
LOCAL_PROJECTION_DEGREE = 40
LOCAL_CHEB_SAMPLE_N = 128
LOCAL_FOURIER_SAMPLE_N = 128
MAX_ABS_LOCAL_FEATURE = 1e25

_CHEB_INDEX = np.arange(LOCAL_CHEB_SAMPLE_N, dtype=np.float64)
_LOCAL_CHEB_T = np.cos(
    np.pi * (_CHEB_INDEX + 0.5) / LOCAL_CHEB_SAMPLE_N
)
_LOCAL_CHEB_U = 0.5 * _LOCAL_CHEB_T
_LOCAL_FOURIER_U = np.linspace(
    -0.5,
    0.5,
    LOCAL_FOURIER_SAMPLE_N,
    endpoint=False,
    dtype=np.float64,
)


@functools.lru_cache(maxsize=4)
def _cheb_to_power_matrix(degree: int) -> np.ndarray:
    """Matrix mapping Chebyshev coefficients in t to power coefficients in t."""
    degree = int(degree)
    matrix = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for basis_index in range(degree + 1):
        basis = np.zeros(degree + 1, dtype=np.float64)
        basis[basis_index] = 1.0
        polynomial = np.polynomial.Chebyshev(basis).convert(
            kind=np.polynomial.Polynomial
        )
        coefficients = np.asarray(polynomial.coef, dtype=np.float64)
        matrix[: len(coefficients), basis_index] = coefficients
    return matrix


def _finite_local_features(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.nan_to_num(
        values,
        nan=0.0,
        posinf=MAX_ABS_LOCAL_FEATURE,
        neginf=-MAX_ABS_LOCAL_FEATURE,
    ).clip(-MAX_ABS_LOCAL_FEATURE, MAX_ABS_LOCAL_FEATURE)


def _pade_from_taylor_training(c: np.ndarray, order: int):
    """Match generate_complex_multirepr_dataset.py [order/order] construction."""
    c = np.asarray(c, dtype=np.float64)
    m = n = int(order)
    if len(c) < m + n + 1:
        raise ValueError(
            f"Need {m + n + 1} Taylor coefficients, received {len(c)}"
        )

    matrix = np.empty((n, n), dtype=np.float64)
    rhs = np.empty(n, dtype=np.float64)

    for row, k in enumerate(range(m + 1, m + n + 1)):
        rhs[row] = -c[k]
        for j in range(1, n + 1):
            matrix[row, j - 1] = c[k - j]

    try:
        q_tail, *_ = np.linalg.lstsq(matrix, rhs, rcond=1e-12)
        denominator = np.concatenate(([1.0], q_tail))
        numerator = np.zeros(m + 1, dtype=np.float64)

        for k in range(m + 1):
            numerator[k] = sum(
                denominator[j] * c[k - j]
                for j in range(0, min(k, n) + 1)
            )

        valid = (
            np.all(np.isfinite(numerator))
            and np.all(np.isfinite(denominator))
            and np.max(np.abs(numerator)) <= MAX_ABS_LOCAL_FEATURE
            and np.max(np.abs(denominator)) <= MAX_ABS_LOCAL_FEATURE
        )
        if valid:
            return numerator, denominator
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        pass

    numerator = np.zeros(m + 1, dtype=np.float64)
    denominator = np.zeros(n + 1, dtype=np.float64)
    denominator[0] = 1.0
    return numerator, denominator


def build_local_representation(
    specification: Dict[str, np.ndarray],
    centers: np.ndarray,
    representation_name: str,
    expected_dimension: int,
):
    """Create local inputs with the same projection used by complex training."""
    centers = np.asarray(centers, dtype=np.float64).reshape(-1)
    lowered = str(representation_name).lower()
    expected_dimension = int(expected_dimension)

    # Fourier training convention:
    # [a0, a1..aK, b1..bK], sampled at 128 equally-spaced points.
    if "fourier" in lowered:
        x = centers[:, None] + _LOCAL_FOURIER_U[None, :]
        values = _finite_local_features(evaluate_equation(specification, x))
        transform = np.fft.rfft(values, axis=1) / LOCAL_FOURIER_SAMPLE_N

        full = np.concatenate(
            [
                transform[:, :1].real,
                2.0 * transform[:, 1:41].real,
                -2.0 * transform[:, 1:41].imag,
            ],
            axis=1,
        )

        harmonics = max(0, (expected_dimension - 1) // 2)
        harmonics = min(harmonics, 40)
        vector = np.concatenate(
            [
                full[:, : harmonics + 1],
                full[:, 41 : 41 + harmonics],
            ],
            axis=1,
        )
        main = base.resize_features(
            _finite_local_features(vector),
            expected_dimension,
        ).astype(np.float32)
        return main, base.RepresentationStore(
            main=main,
            representation_name=representation_name,
        )

    # Taylor/Chebyshev/Padé all start from one degree-40, 128-node
    # Chebyshev projection in the training generator.
    x = centers[:, None] + _LOCAL_CHEB_U[None, :]
    values = _finite_local_features(evaluate_equation(specification, x))

    transformed = dct(values, type=2, norm=None, axis=1)
    cheb = transformed[:, : LOCAL_PROJECTION_DEGREE + 1]
    cheb = cheb / LOCAL_CHEB_SAMPLE_N
    cheb[:, 0] *= 0.5
    cheb = _finite_local_features(cheb)

    if "cheb" in lowered or "chebyshev" in lowered:
        main = base.resize_features(
            cheb[:, :expected_dimension],
            expected_dimension,
        ).astype(np.float32)
        return main, base.RepresentationStore(
            main=main,
            representation_name=representation_name,
        )

    conversion = _cheb_to_power_matrix(LOCAL_PROJECTION_DEGREE)
    power_t = cheb @ conversion.T
    power_x = power_t * np.exp2(
        np.arange(LOCAL_PROJECTION_DEGREE + 1, dtype=np.float64)
    )[None, :]
    power_x = _finite_local_features(power_x)

    if "pade" in lowered:
        order = base.representation_order(lowered, 20)
        order = int(min(max(order, 1), 20))
        numerators = np.zeros((len(centers), order + 1), dtype=np.float64)
        denominators = np.zeros((len(centers), order + 1), dtype=np.float64)

        for row_index, coefficients in enumerate(power_x):
            numerator, denominator = _pade_from_taylor_training(
                coefficients,
                order,
            )
            numerators[row_index] = numerator
            denominators[row_index] = denominator

        numerators = _finite_local_features(numerators).astype(np.float32)
        denominators = _finite_local_features(denominators).astype(np.float32)
        fallback = np.concatenate([numerators, denominators], axis=1)
        main = base.resize_features(fallback, expected_dimension).astype(np.float32)
        return main, base.RepresentationStore(
            main=main,
            numerator=numerators,
            denominator=denominators,
            representation_name=representation_name,
        )

    # Taylor/Maclaurin: training stores degree-40 projection and slices it.
    main = base.resize_features(
        power_x[:, :expected_dimension],
        expected_dimension,
    ).astype(np.float32)
    return main, base.RepresentationStore(
        main=main,
        representation_name=representation_name,
    )


# ---------------------------------------------------------------------------
# Prefix-program interval inference
# ---------------------------------------------------------------------------


def _resolve_interval_checkpoint(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return path

    candidates = sorted(path.rglob("best.pt"))
    if not candidates:
        raise FileNotFoundError(f"No best.pt under {path}")

    readable: List[Tuple[Tuple[float, float, int, float], Path]] = []
    for candidate in candidates:
        try:
            checkpoint = torch.load(
                candidate,
                map_location="cpu",
                weights_only=False,
            )
        except Exception as error:
            print(
                f"[SKIP BROKEN INTERVAL] {candidate}: "
                f"{type(error).__name__}: {error}"
            )
            continue

        if checkpoint.get("schema") != "global_interval_program_v1":
            continue

        metrics = checkpoint.get("metrics", {})
        score = float(metrics.get("val_score", metrics.get("top5_hit", -math.inf)))
        top25 = float(metrics.get("top25_hit", -math.inf))
        epoch = int(checkpoint.get("epoch", -1))
        readable.append(
            ((score, top25, epoch, candidate.stat().st_mtime), candidate)
        )

    if not readable:
        raise RuntimeError(f"No readable program interval checkpoint under {path}")

    readable.sort(key=lambda item: item[0], reverse=True)
    return readable[0][1]


def _filled_candidates(
    decoded_row: np.ndarray,
    logit_row: np.ndarray,
    nearest_center: int,
    requested_top_k: int,
    maximum_center: int,
) -> List[int]:
    order = np.argsort(-logit_row)
    values: List[int] = []
    seen = set()

    for column in order.tolist():
        center = int(decoded_row[column])
        center = min(max(center, -maximum_center), maximum_center)
        if center not in seen:
            seen.add(center)
            values.append(center)
        if len(values) >= requested_top_k:
            return values

    seeds = list(values)
    nearest_center = min(max(int(nearest_center), -maximum_center), maximum_center)
    if nearest_center not in seen:
        seen.add(nearest_center)
        values.append(nearest_center)

    radius = 1
    while len(values) < requested_top_k:
        active_seeds = seeds if seeds else [nearest_center]
        for seed in active_seeds:
            for candidate in (seed - radius, seed + radius):
                candidate = min(max(candidate, -maximum_center), maximum_center)
                if candidate not in seen:
                    seen.add(candidate)
                    values.append(candidate)
                if len(values) >= requested_top_k:
                    break
            if len(values) >= requested_top_k:
                break
        radius += 1
        if radius > 2 * maximum_center + 4:
            break

    while len(values) < requested_top_k:
        values.append(values[-1] if values else 0)

    return values[:requested_top_k]


@torch.no_grad()
def predict_intervals(
    data: Dict[str, np.ndarray],
    checkpoint_path: str,
    interval_module,
    device: torch.device,
    requested_top_k: int,
    batch_size: int,
):
    checkpoint_path = _resolve_interval_checkpoint(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("schema") != "global_interval_program_v1":
        raise ValueError(
            f"Not a global_interval_program_v1 checkpoint: {checkpoint_path}"
        )

    checkpoint_args = checkpoint.get("args", {})
    mask_affine = bool(object_value(checkpoint_args, "mask_affine", False))
    backbone = str(object_value(checkpoint_args, "model", "transformer"))
    trained_top_k = int(object_value(checkpoint_args, "top_k", 25))
    center_scale = float(object_value(checkpoint_args, "center_scale", 8.0))
    max_decode_center = float(
        object_value(checkpoint_args, "max_decode_center", 64.0)
    )
    d_model = int(object_value(checkpoint_args, "d_model", 160))
    num_ops = int(object_value(checkpoint_args, "num_ops", expr.NUM_OPS))
    maximum_nodes = int(
        object_value(
            checkpoint_args,
            "max_nodes",
            np.asarray(data["program_op"]).shape[1],
        )
    )
    maximum_length = int(
        object_value(checkpoint_args, "max_len", maximum_nodes + 3)
    )

    model = interval_module.GlobalIntervalModel(
        backbone,
        trained_top_k,
        num_ops,
        maximum_length,
        d_model,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    program_op, program_value, program_node_count = adapt_program_width(
        np.asarray(data["program_op"]),
        np.asarray(data["program_value"]),
        np.asarray(data["program_node_count"]),
        maximum_nodes,
    )

    affine_a = np.asarray(data.get("model_affine_a", data["affine_a"]), dtype=np.float32)
    affine_b = np.asarray(data.get("model_affine_b", data["affine_b"]), dtype=np.float32)
    n = len(affine_a)

    output_centers = np.zeros((n, requested_top_k), dtype=np.int64)
    nearest_output = np.zeros(n, dtype=np.int64)

    amp_enabled = device.type == "cuda"
    bf16_supported = (
        device.type == "cuda"
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if bf16_supported else torch.float16
    maximum_center_integer = int(round(max_decode_center))

    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)

        roles, ops, nums, token_mask = interval_module.tokenize_program_batch(
            program_op[start:end],
            program_value[start:end],
            program_node_count[start:end],
            affine_a[start:end],
            affine_b[start:end],
            mask_affine=mask_affine,
        )

        roles = torch.from_numpy(roles).to(device, non_blocking=True)
        ops = torch.from_numpy(ops).to(device, non_blocking=True)
        nums = torch.from_numpy(nums).to(device, non_blocking=True)
        token_mask = torch.from_numpy(token_mask).to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            pred_z, logits, nearest_z = model(
                roles,
                ops,
                nums,
                token_mask,
            )

        decoded = interval_module.z_to_center_torch(
            pred_z,
            center_scale,
            max_decode_center,
        ).to(torch.int64)
        nearest_decoded = interval_module.z_to_center_torch(
            nearest_z,
            center_scale,
            max_decode_center,
        ).to(torch.int64)

        decoded_np = decoded.detach().cpu().numpy()
        logits_np = logits.detach().float().cpu().numpy()
        nearest_np = nearest_decoded.detach().cpu().numpy()

        for local_row in range(end - start):
            output_centers[start + local_row] = _filled_candidates(
                decoded_np[local_row],
                logits_np[local_row],
                int(nearest_np[local_row]),
                int(requested_top_k),
                maximum_center_integer,
            )
            nearest_output[start + local_row] = int(nearest_np[local_row])

        print(
            f"Interval inference: {end}/{n}",
            flush=True,
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Program interval checkpoint:", checkpoint_path)
    print("Program interval backbone  :", backbone)
    print("Program interval trained K :", trained_top_k)
    print("Program interval requested K:", requested_top_k)
    print("Affine tokens masked     :", mask_affine)

    return output_centers, nearest_output, backbone


# Patch the original evaluator module. Functions defined in the original module
# resolve these names through base.__dict__ at runtime.
base.load_test_data = load_test_data
base.evaluate_equation = evaluate_equation
base.evaluate_derivative = evaluate_derivative
base.predict_intervals = predict_intervals
base.build_local_representation = build_local_representation

# Re-export every original helper so agent_cascade_root_recovery.py can import
# this file as a drop-in evaluator.
for _name in dir(base):
    if _name.startswith("__"):
        continue
    if _name not in globals():
        globals()[_name] = getattr(base, _name)

# Keep patched functions public after the re-export.
globals()["load_test_data"] = load_test_data
globals()["evaluate_equation"] = evaluate_equation
globals()["evaluate_derivative"] = evaluate_derivative
globals()["predict_intervals"] = predict_intervals
globals()["build_local_representation"] = build_local_representation


if __name__ == "__main__":
    base.main()
