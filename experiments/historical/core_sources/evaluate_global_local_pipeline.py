#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Global interval model
    -> Top-K interval centers
    -> local Taylor/Padé/Fourier/Chebyshev representation
    -> existing local regression checkpoint
    -> x0 = center + u
    -> safeguarded Newton
    -> grid bracket + bisection fallback
    -> grid-seeded Newton fallback
    -> residual/domain validation
    -> CSV/JSON summary

필요한 global interval module API:
    tokenize_batch
    GlobalIntervalModel
    z_to_center_torch
    ordered_unique_candidates

필요한 train_root.py API:
    build_model
    load_representation
    signed_log (optional fallback provided)

Checkpoint:
    global best.pt:
        model_state
        args.model
        args.top_k
        args.center_scale
        args.max_decode_center

    local best.pt:
        model_state
        args.model
        args.representation
        norm_mean
        norm_std
"""

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


# ============================================================
# Atom IDs
# ============================================================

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


# ============================================================
# Generic helpers
# ============================================================

def argument_value(
    object_or_dict: Any,
    key: str,
    default: Any = None,
) -> Any:
    if isinstance(object_or_dict, dict):
        return object_or_dict.get(key, default)
    return getattr(
        object_or_dict,
        key,
        default,
    )


def import_module_from_path(
    path: str,
    module_name: str,
):
    resolved = str(
        Path(path).expanduser().resolve()
    )

    if not os.path.isfile(resolved):
        raise FileNotFoundError(resolved)

    specification = (
        importlib.util.spec_from_file_location(
            module_name,
            resolved,
        )
    )

    if (
        specification is None
        or specification.loader is None
    ):
        raise RuntimeError(
            f"Could not import {resolved}"
        )

    module = importlib.util.module_from_spec(
        specification
    )
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    return module


def discover_checkpoints(
    root: str,
    include_pattern: Optional[str] = None,
) -> List[str]:
    path = Path(root).expanduser().resolve()

    if path.is_file():
        checkpoints = [str(path)]
    elif path.is_dir():
        checkpoints = sorted(
            str(checkpoint)
            for checkpoint in path.rglob("best.pt")
        )
    else:
        raise FileNotFoundError(path)

    if include_pattern:
        regular_expression = re.compile(
            include_pattern,
            re.IGNORECASE,
        )
        checkpoints = [
            checkpoint
            for checkpoint in checkpoints
            if regular_expression.search(checkpoint)
        ]

    if not checkpoints:
        raise RuntimeError(
            f"No matching best.pt checkpoint: {path}"
        )

    return checkpoints


def discover_test_shards(
    data_dir: str,
) -> List[str]:
    path = Path(data_dir).expanduser().resolve()

    files = sorted(
        path.glob("test_shard*.npz")
    )

    if not files:
        all_files = sorted(
            path.glob("*_shard_*.npz")
        )

        if len(all_files) >= 20:
            files = all_files[18:20]
        else:
            files = all_files

    if not files:
        raise RuntimeError(
            f"No test shards in {path}"
        )

    return [
        str(file)
        for file in files
    ]


def load_test_data(
    files: List[str],
    max_samples: int = 0,
) -> Dict[str, np.ndarray]:
    required_keys = [
        "bias",
        "n_terms",
        "atom_type",
        "atom_coef",
        "atom_p1",
        "atom_p2",
        "affine_a",
        "affine_b",
        "roots_all",
        "root_count",
        "root_nearest",
        "target_centers",
        "target_mask",
        "valid_x_lo",
        "valid_x_hi",
        "template_id",
        "equation_id",
    ]

    parts: Dict[str, List[np.ndarray]] = {
        key: []
        for key in required_keys
    }

    for file in files:
        with np.load(
            file,
            allow_pickle=False,
        ) as data:
            row_count = len(data["bias"])

            for key in required_keys:
                if key in data:
                    parts[key].append(
                        np.asarray(data[key])
                    )
                elif key == "valid_x_lo":
                    parts[key].append(
                        np.full(
                            row_count,
                            -np.inf,
                            dtype=np.float64,
                        )
                    )
                elif key == "valid_x_hi":
                    parts[key].append(
                        np.full(
                            row_count,
                            np.inf,
                            dtype=np.float64,
                        )
                    )
                elif key == "template_id":
                    parts[key].append(
                        np.zeros(
                            row_count,
                            dtype=np.uint8,
                        )
                    )
                elif key == "equation_id":
                    parts[key].append(
                        np.arange(
                            row_count,
                            dtype=np.uint64,
                        )
                    )
                else:
                    raise KeyError(
                        f"{file}: missing {key}"
                    )

    combined = {
        key: np.concatenate(
            value,
            axis=0,
        )
        for key, value in parts.items()
    }

    if max_samples > 0:
        combined = {
            key: value[:max_samples]
            for key, value in combined.items()
        }

    return combined


def subset_spec(
    specification: Dict[str, np.ndarray],
    indices,
) -> Dict[str, np.ndarray]:
    return {
        key: value[indices]
        for key, value in specification.items()
    }


def repeat_spec(
    specification: Dict[str, np.ndarray],
    repeats: int,
) -> Dict[str, np.ndarray]:
    return {
        key: np.repeat(
            value,
            repeats,
            axis=0,
        )
        for key, value in specification.items()
    }


def safe_residual(values: np.ndarray) -> np.ndarray:
    values = np.asarray(
        values,
        dtype=np.float64,
    )
    return np.where(
        np.isfinite(values),
        np.abs(values),
        np.inf,
    )


def safe_name(text: str) -> str:
    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        text,
    )


# ============================================================
# Original transformed equation f(x)=g(a*x+b)
# ============================================================

def evaluate_equation(
    specification: Dict[str, np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    sample_count = x.shape[0]
    dimensions = x.ndim

    row_shape = (
        sample_count,
    ) + (1,) * (dimensions - 1)

    affine_a = specification["affine_a"].reshape(
        row_shape
    )
    affine_b = specification["affine_b"].reshape(
        row_shape
    )

    z = affine_a * x + affine_b

    result = np.broadcast_to(
        specification["bias"].reshape(
            row_shape
        ),
        x.shape,
    ).copy()

    with np.errstate(
        over="ignore",
        invalid="ignore",
        divide="ignore",
    ):
        term_count = specification[
            "atom_type"
        ].shape[1]

        for term_index in range(term_count):
            active = (
                specification["n_terms"]
                > term_index
            )

            for atom in range(11):
                rows = (
                    active
                    & (
                        specification["atom_type"][
                            :,
                            term_index,
                        ]
                        == atom
                    )
                )

                if not rows.any():
                    continue

                current_z = z[rows]

                coefficient = specification[
                    "atom_coef"
                ][rows, term_index].reshape(
                    (-1,) + (1,) * (dimensions - 1)
                )
                p1 = specification[
                    "atom_p1"
                ][rows, term_index].reshape(
                    (-1,) + (1,) * (dimensions - 1)
                )
                p2 = specification[
                    "atom_p2"
                ][rows, term_index].reshape(
                    (-1,) + (1,) * (dimensions - 1)
                )

                if atom == ATOM_POLY:
                    degree = np.rint(
                        p1
                    ).astype(np.int64)
                    value = current_z**degree

                elif atom == ATOM_SIN:
                    value = np.sin(
                        p1 * current_z + p2
                    )

                elif atom == ATOM_COS:
                    value = np.cos(
                        p1 * current_z + p2
                    )

                elif atom == ATOM_EXP:
                    value = np.exp(
                        np.clip(
                            p1 * current_z,
                            -700.0,
                            700.0,
                        )
                    )

                elif atom == ATOM_LOG1P:
                    value = np.log1p(
                        p1 * current_z
                    )

                elif atom == ATOM_INV_LINEAR:
                    value = 1.0 / (
                        1.0 + p1 * current_z
                    )

                elif atom == ATOM_INV_QUAD:
                    value = 1.0 / (
                        1.0
                        + p1
                        * current_z
                        * current_z
                    )

                elif atom == ATOM_SINH:
                    value = np.sinh(
                        np.clip(
                            p1 * current_z,
                            -40.0,
                            40.0,
                        )
                    )

                elif atom == ATOM_COSH:
                    value = np.cosh(
                        np.clip(
                            p1 * current_z,
                            -40.0,
                            40.0,
                        )
                    )

                elif atom == ATOM_ATAN:
                    value = np.arctan(
                        p1 * current_z
                    )

                elif atom == ATOM_SQRT1P:
                    value = np.sqrt(
                        1.0 + p1 * current_z
                    )

                else:
                    raise ValueError(
                        f"Unknown atom {atom}"
                    )

                result[rows] += (
                    coefficient * value
                )

    return result


def evaluate_derivative(
    specification: Dict[str, np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    sample_count = x.shape[0]
    dimensions = x.ndim

    row_shape = (
        sample_count,
    ) + (1,) * (dimensions - 1)

    affine_a = specification["affine_a"].reshape(
        row_shape
    )
    affine_b = specification["affine_b"].reshape(
        row_shape
    )

    z = affine_a * x + affine_b
    result = np.zeros_like(x)

    with np.errstate(
        over="ignore",
        invalid="ignore",
        divide="ignore",
    ):
        term_count = specification[
            "atom_type"
        ].shape[1]

        for term_index in range(term_count):
            active = (
                specification["n_terms"]
                > term_index
            )

            for atom in range(11):
                rows = (
                    active
                    & (
                        specification["atom_type"][
                            :,
                            term_index,
                        ]
                        == atom
                    )
                )

                if not rows.any():
                    continue

                current_z = z[rows]
                current_affine_a = affine_a[rows]

                coefficient = specification[
                    "atom_coef"
                ][rows, term_index].reshape(
                    (-1,) + (1,) * (dimensions - 1)
                )
                p1 = specification[
                    "atom_p1"
                ][rows, term_index].reshape(
                    (-1,) + (1,) * (dimensions - 1)
                )
                p2 = specification[
                    "atom_p2"
                ][rows, term_index].reshape(
                    (-1,) + (1,) * (dimensions - 1)
                )

                if atom == ATOM_POLY:
                    degree = np.rint(
                        p1
                    ).astype(np.int64)
                    derivative_z = (
                        degree
                        * current_z ** (degree - 1)
                    )

                elif atom == ATOM_SIN:
                    derivative_z = (
                        p1
                        * np.cos(
                            p1 * current_z + p2
                        )
                    )

                elif atom == ATOM_COS:
                    derivative_z = (
                        -p1
                        * np.sin(
                            p1 * current_z + p2
                        )
                    )

                elif atom == ATOM_EXP:
                    derivative_z = (
                        p1
                        * np.exp(
                            np.clip(
                                p1 * current_z,
                                -700.0,
                                700.0,
                            )
                        )
                    )

                elif atom == ATOM_LOG1P:
                    derivative_z = (
                        p1
                        / (
                            1.0
                            + p1 * current_z
                        )
                    )

                elif atom == ATOM_INV_LINEAR:
                    derivative_z = (
                        -p1
                        / (
                            1.0
                            + p1 * current_z
                        ) ** 2
                    )

                elif atom == ATOM_INV_QUAD:
                    derivative_z = (
                        -2.0
                        * p1
                        * current_z
                        / (
                            1.0
                            + p1
                            * current_z
                            * current_z
                        ) ** 2
                    )

                elif atom == ATOM_SINH:
                    derivative_z = (
                        p1
                        * np.cosh(
                            np.clip(
                                p1 * current_z,
                                -40.0,
                                40.0,
                            )
                        )
                    )

                elif atom == ATOM_COSH:
                    derivative_z = (
                        p1
                        * np.sinh(
                            np.clip(
                                p1 * current_z,
                                -40.0,
                                40.0,
                            )
                        )
                    )

                elif atom == ATOM_ATAN:
                    derivative_z = (
                        p1
                        / (
                            1.0
                            + (
                                p1 * current_z
                            ) ** 2
                        )
                    )

                elif atom == ATOM_SQRT1P:
                    derivative_z = (
                        0.5
                        * p1
                        / np.sqrt(
                            1.0
                            + p1 * current_z
                        )
                    )

                else:
                    raise ValueError(
                        f"Unknown atom {atom}"
                    )

                result[rows] += (
                    coefficient
                    * derivative_z
                    * current_affine_a
                )

    return result


# ============================================================
# Safeguarded numerical refinement
# ============================================================

def opposite_or_zero_sign(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    return (
        np.isfinite(left)
        & np.isfinite(right)
        & (
            (left == 0.0)
            | (right == 0.0)
            | (
                np.signbit(left)
                != np.signbit(right)
            )
        )
    )


def refine_candidates(
    specification: Dict[str, np.ndarray],
    initial_x: np.ndarray,
    centers: np.ndarray,
    valid_lo: np.ndarray,
    valid_hi: np.ndarray,
    newton_iters: int = 20,
    grid_points: int = 129,
    residual_tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    lower = np.maximum(
        centers - 0.5,
        valid_lo,
    )
    upper = np.minimum(
        centers + 0.5,
        valid_hi,
    )

    valid_interval = lower < upper

    x = np.clip(
        initial_x,
        lower,
        upper,
    )

    fx = evaluate_equation(
        specification,
        x,
    )

    best_x = x.copy()
    best_residual = safe_residual(fx)
    best_residual[~valid_interval] = np.inf

    # --------------------------------------------------------
    # Direct safeguarded Newton
    # --------------------------------------------------------

    for _ in range(newton_iters):
        derivative = evaluate_derivative(
            specification,
            x,
        )

        active = (
            valid_interval
            & np.isfinite(fx)
            & np.isfinite(derivative)
            & (np.abs(derivative) > 1e-12)
            & (best_residual > residual_tol)
        )

        if not active.any():
            break

        step = np.zeros_like(x)
        step[active] = np.clip(
            -fx[active] / derivative[active],
            -0.25,
            0.25,
        )

        candidate = np.clip(
            x + step,
            lower,
            upper,
        )

        candidate_fx = evaluate_equation(
            specification,
            candidate,
        )
        candidate_residual = safe_residual(
            candidate_fx
        )

        # residual이 악화되면 backtracking
        for _ in range(8):
            bad = (
                active
                & (
                    candidate_residual
                    >= safe_residual(fx)
                )
            )

            if not bad.any():
                break

            candidate[bad] = 0.5 * (
                candidate[bad] + x[bad]
            )

            refreshed = evaluate_equation(
                subset_spec(
                    specification,
                    bad,
                ),
                candidate[bad],
            )

            candidate_fx[bad] = refreshed
            candidate_residual[bad] = (
                safe_residual(refreshed)
            )

        improved_current = (
            active
            & (
                candidate_residual
                < safe_residual(fx)
            )
        )

        x[improved_current] = candidate[
            improved_current
        ]
        fx[improved_current] = candidate_fx[
            improved_current
        ]

        improved_best = (
            improved_current
            & (
                candidate_residual
                < best_residual
            )
        )

        best_x[improved_best] = candidate[
            improved_best
        ]
        best_residual[improved_best] = (
            candidate_residual[
                improved_best
            ]
        )

    # --------------------------------------------------------
    # Grid sign-change + bisection fallback
    # --------------------------------------------------------

    unresolved = (
        valid_interval
        & (
            best_residual
            > residual_tol
        )
    )

    if unresolved.any():
        unresolved_indices = np.flatnonzero(
            unresolved
        )

        unresolved_spec = subset_spec(
            specification,
            unresolved_indices,
        )

        normalized_grid = np.linspace(
            0.0,
            1.0,
            grid_points,
            dtype=np.float64,
        )

        grid = (
            lower[unresolved_indices, None]
            + (
                upper[unresolved_indices, None]
                - lower[unresolved_indices, None]
            )
            * normalized_grid[None, :]
        )

        grid_values = evaluate_equation(
            unresolved_spec,
            grid,
        )
        grid_residual = safe_residual(
            grid_values
        )

        left_values = grid_values[:, :-1]
        right_values = grid_values[:, 1:]

        sign_change = opposite_or_zero_sign(
            left_values,
            right_values,
        )

        midpoints = 0.5 * (
            grid[:, :-1]
            + grid[:, 1:]
        )

        distance_from_prediction = np.where(
            sign_change,
            np.abs(
                midpoints
                - best_x[
                    unresolved_indices,
                    None,
                ]
            ),
            np.inf,
        )

        selected_bracket = np.argmin(
            distance_from_prediction,
            axis=1,
        )

        has_bracket = np.isfinite(
            distance_from_prediction[
                np.arange(
                    len(unresolved_indices)
                ),
                selected_bracket,
            ]
        )

        if has_bracket.any():
            local_rows = np.flatnonzero(
                has_bracket
            )
            original_rows = unresolved_indices[
                local_rows
            ]
            bracket_indices = selected_bracket[
                local_rows
            ]

            bracket_spec = subset_spec(
                unresolved_spec,
                local_rows,
            )

            bracket_lo = grid[
                local_rows,
                bracket_indices,
            ].copy()
            bracket_hi = grid[
                local_rows,
                bracket_indices + 1,
            ].copy()

            f_lo = left_values[
                local_rows,
                bracket_indices,
            ].copy()

            for _ in range(60):
                midpoint = 0.5 * (
                    bracket_lo + bracket_hi
                )
                f_mid = evaluate_equation(
                    bracket_spec,
                    midpoint,
                )

                root_in_left = opposite_or_zero_sign(
                    f_lo,
                    f_mid,
                )

                bracket_hi[root_in_left] = (
                    midpoint[root_in_left]
                )

                bracket_lo[~root_in_left] = (
                    midpoint[~root_in_left]
                )
                f_lo[~root_in_left] = (
                    f_mid[~root_in_left]
                )

            bisection_x = 0.5 * (
                bracket_lo + bracket_hi
            )
            bisection_residual = safe_residual(
                evaluate_equation(
                    bracket_spec,
                    bisection_x,
                )
            )

            improved = (
                bisection_residual
                < best_residual[original_rows]
            )

            best_x[
                original_rows[improved]
            ] = bisection_x[improved]

            best_residual[
                original_rows[improved]
            ] = bisection_residual[improved]

        # ----------------------------------------------------
        # Even/tangent root fallback:
        # minimum grid residual에서 Newton 재시작
        # ----------------------------------------------------

        minimum_indices = np.argmin(
            grid_residual,
            axis=1,
        )

        seeded_x = grid[
            np.arange(
                len(unresolved_indices)
            ),
            minimum_indices,
        ].copy()

        seeded_fx = evaluate_equation(
            unresolved_spec,
            seeded_x,
        )
        seeded_residual = safe_residual(
            seeded_fx
        )

        for _ in range(newton_iters):
            derivative = evaluate_derivative(
                unresolved_spec,
                seeded_x,
            )

            active = (
                np.isfinite(seeded_fx)
                & np.isfinite(derivative)
                & (
                    np.abs(derivative)
                    > 1e-12
                )
            )

            step = np.zeros_like(seeded_x)
            step[active] = np.clip(
                -seeded_fx[active]
                / derivative[active],
                -0.25,
                0.25,
            )

            candidate = np.clip(
                seeded_x + step,
                lower[unresolved_indices],
                upper[unresolved_indices],
            )

            candidate_fx = evaluate_equation(
                unresolved_spec,
                candidate,
            )
            candidate_residual = safe_residual(
                candidate_fx
            )

            improved = (
                active
                & (
                    candidate_residual
                    < seeded_residual
                )
            )

            seeded_x[improved] = candidate[
                improved
            ]
            seeded_fx[improved] = candidate_fx[
                improved
            ]
            seeded_residual[improved] = (
                candidate_residual[improved]
            )

        improved = (
            seeded_residual
            < best_residual[
                unresolved_indices
            ]
        )

        best_x[
            unresolved_indices[improved]
        ] = seeded_x[improved]

        best_residual[
            unresolved_indices[improved]
        ] = seeded_residual[improved]

    return best_x, best_residual


# ============================================================
# Local representation construction
# ============================================================

class RepresentationStore:
    """
    train_root.py::load_representation가 np.load 결과처럼
    key를 조회할 수 있도록 하는 adapter.
    """

    def __init__(
        self,
        main: np.ndarray,
        numerator: Optional[np.ndarray] = None,
        denominator: Optional[np.ndarray] = None,
        representation_name: str = "",
    ):
        self.main = main
        self.numerator = numerator
        self.denominator = denominator
        self.representation_name = representation_name

        self.files = [
            representation_name,
            "representation",
            "coeffs",
            "x",
            "features",
            "taylor",
            "fourier",
            "chebyshev",
            "cheb",
            "pade",
            "pade_num",
            "pade_den",
            "numerator",
            "denominator",
        ]

    def __contains__(self, key: str) -> bool:
        return True

    def keys(self):
        return self.files

    def __getitem__(self, key: str):
        lowered = str(key).lower()

        if (
            "num" in lowered
            and self.numerator is not None
        ):
            return self.numerator

        if (
            "den" in lowered
            and self.denominator is not None
        ):
            return self.denominator

        return self.main


def representation_order(
    name: str,
    default: int,
) -> int:
    match = re.search(r"(\d+)", name)
    if match:
        return int(match.group(1))
    return default


def sanitize_coefficients(
    values: np.ndarray,
) -> np.ndarray:
    values = np.nan_to_num(
        np.asarray(values, dtype=np.float64),
        nan=0.0,
        posinf=1e30,
        neginf=-1e30,
    )
    return np.clip(
        values,
        -1e30,
        1e30,
    )


def resize_features(
    values: np.ndarray,
    expected_dimension: int,
) -> np.ndarray:
    values = sanitize_coefficients(values)

    if values.shape[1] == expected_dimension:
        return values.astype(np.float32)

    output = np.zeros(
        (
            len(values),
            expected_dimension,
        ),
        dtype=np.float64,
    )

    copied_dimension = min(
        expected_dimension,
        values.shape[1],
    )

    output[
        :,
        :copied_dimension,
    ] = values[
        :,
        :copied_dimension,
    ]

    return output.astype(np.float32)


@functools.lru_cache(maxsize=64)
def approximation_matrices(
    degree: int,
    sample_count: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    # Chebyshev-Gauss nodes on [-0.5, 0.5]
    cheb_nodes = np.cos(
        np.pi
        * (
            np.arange(sample_count)
            + 0.5
        )
        / sample_count
    )
    u_nodes = 0.5 * cheb_nodes

    vandermonde = (
        np.polynomial.chebyshev.chebvander(
            cheb_nodes,
            degree,
        )
    )
    pseudoinverse = np.linalg.pinv(
        vandermonde
    )

    # Chebyshev basis coefficient -> power(t) coefficient
    conversion = np.zeros(
        (
            degree + 1,
            degree + 1,
        ),
        dtype=np.float64,
    )

    for basis_index in range(
        degree + 1
    ):
        unit = np.zeros(
            degree + 1,
            dtype=np.float64,
        )
        unit[basis_index] = 1.0

        power = (
            np.polynomial.Chebyshev(unit)
            .convert(
                kind=np.polynomial.Polynomial
            )
            .coef
        )

        conversion[
            : len(power),
            basis_index,
        ] = power

    return (
        u_nodes,
        pseudoinverse,
        conversion,
    )


def pade_from_taylor(
    taylor_coefficients: np.ndarray,
    order: int,
) -> Tuple[np.ndarray, np.ndarray]:
    coefficients = np.asarray(
        taylor_coefficients,
        dtype=np.float64,
    )

    denominator = np.zeros(
        order + 1,
        dtype=np.float64,
    )
    denominator[0] = 1.0

    linear_matrix = np.zeros(
        (order, order),
        dtype=np.float64,
    )
    right_hand_side = np.zeros(
        order,
        dtype=np.float64,
    )

    for row, coefficient_index in enumerate(
        range(order + 1, 2 * order + 1)
    ):
        right_hand_side[row] = (
            -coefficients[coefficient_index]
            if coefficient_index
            < len(coefficients)
            else 0.0
        )

        for denominator_index in range(
            1,
            order + 1,
        ):
            taylor_index = (
                coefficient_index
                - denominator_index
            )

            if (
                0
                <= taylor_index
                < len(coefficients)
            ):
                linear_matrix[
                    row,
                    denominator_index - 1,
                ] = coefficients[taylor_index]

    try:
        denominator[1:] = np.linalg.solve(
            linear_matrix,
            right_hand_side,
        )
    except np.linalg.LinAlgError:
        denominator[1:] = np.linalg.lstsq(
            linear_matrix,
            right_hand_side,
            rcond=1e-10,
        )[0]

    numerator = np.zeros(
        order + 1,
        dtype=np.float64,
    )

    for power_index in range(order + 1):
        numerator[power_index] = sum(
            denominator[denominator_index]
            * coefficients[
                power_index
                - denominator_index
            ]
            for denominator_index
            in range(
                min(
                    power_index,
                    order,
                )
                + 1
            )
            if (
                power_index
                - denominator_index
                < len(coefficients)
            )
        )

    return numerator, denominator


def build_local_representation(
    specification: Dict[str, np.ndarray],
    centers: np.ndarray,
    representation_name: str,
    expected_dimension: int,
) -> Tuple[
    np.ndarray,
    RepresentationStore,
]:
    lowered = representation_name.lower()

    order = representation_order(
        lowered,
        max(
            1,
            expected_dimension - 1,
        ),
    )

    numerator = None
    denominator = None

    # --------------------------------------------------------
    # Fourier representation on u in [-0.5, 0.5)
    # output convention:
    # [a0, cos_1..cos_H, sin_1..sin_H]
    # --------------------------------------------------------

    if "fourier" in lowered:
        harmonics = max(
            order,
            (expected_dimension - 1) // 2,
        )
        sample_count = max(
            128,
            4 * harmonics + 4,
        )

        local_u = np.linspace(
            -0.5,
            0.5,
            sample_count,
            endpoint=False,
            dtype=np.float64,
        )

        x = (
            centers[:, None]
            + local_u[None, :]
        )

        values = sanitize_coefficients(
            evaluate_equation(
                specification,
                x,
            )
        )

        transform = np.fft.rfft(
            values,
            axis=1,
        ) / sample_count

        vector = np.concatenate(
            [
                transform[:, :1].real,
                2.0
                * transform[
                    :,
                    1 : harmonics + 1,
                ].real,
                -2.0
                * transform[
                    :,
                    1 : harmonics + 1,
                ].imag,
            ],
            axis=1,
        )

        main = resize_features(
            vector,
            expected_dimension,
        )

        return (
            main,
            RepresentationStore(
                main=main,
                representation_name=(
                    representation_name
                ),
            ),
        )

    # --------------------------------------------------------
    # Taylor / Chebyshev / Padé
    # --------------------------------------------------------

    if "pade" in lowered:
        approximation_degree = 2 * order
    else:
        approximation_degree = max(
            order,
            expected_dimension - 1,
        )

    sample_count = max(
        129,
        2 * approximation_degree + 33,
    )

    (
        local_u,
        cheb_pseudoinverse,
        conversion,
    ) = approximation_matrices(
        approximation_degree,
        sample_count,
    )

    values = sanitize_coefficients(
        evaluate_equation(
            specification,
            centers[:, None]
            + local_u[None, :],
        )
    )

    chebyshev_coefficients = (
        values
        @ cheb_pseudoinverse.T
    )

    if (
        "cheb" in lowered
        or "chebyshev" in lowered
    ):
        vector = chebyshev_coefficients[
            :,
            : order + 1,
        ]

    else:
        # t = 2u이므로 power(t)의 k차 계수를
        # power(u)로 바꾸려면 2^k를 곱한다.
        power_t = (
            chebyshev_coefficients
            @ conversion.T
        )

        power_u = (
            power_t
            * (
                2.0
                ** np.arange(
                    approximation_degree + 1
                )
            )[None, :]
        )

        if "pade" in lowered:
            numerators = []
            denominators = []

            for row in power_u:
                current_numerator, current_denominator = (
                    pade_from_taylor(
                        row,
                        order,
                    )
                )
                numerators.append(
                    current_numerator
                )
                denominators.append(
                    current_denominator
                )

            numerator = sanitize_coefficients(
                np.asarray(numerators)
            )
            denominator = sanitize_coefficients(
                np.asarray(denominators)
            )

            vector = np.concatenate(
                [
                    numerator,
                    denominator,
                ],
                axis=1,
            )

        else:
            vector = power_u[
                :,
                : order + 1,
            ]

    main = resize_features(
        vector,
        expected_dimension,
    )

    store = RepresentationStore(
        main=main,
        numerator=(
            numerator.astype(np.float32)
            if numerator is not None
            else None
        ),
        denominator=(
            denominator.astype(np.float32)
            if denominator is not None
            else None
        ),
        representation_name=representation_name,
    )

    return main, store


def load_with_existing_convention(
    train_root_module,
    store: RepresentationStore,
    representation_name: str,
    fallback: np.ndarray,
) -> np.ndarray:
    try:
        loaded = train_root_module.load_representation(
            store,
            representation_name,
        )

        loaded = np.asarray(
            loaded,
            dtype=np.float32,
        )

        if loaded.ndim == 1:
            loaded = loaded[None, :]

        if len(loaded) == len(fallback):
            return loaded

    except Exception as exception:
        print(
            "[WARN] load_representation fallback:",
            representation_name,
            type(exception).__name__,
            str(exception),
        )

    return fallback



# ============================================================
# Correct structured local representations
# ============================================================

def infer_representation_layout(
    representation_name: str,
    normalization_mean: np.ndarray,
) -> Tuple[int, int]:
    """
    checkpoint와 representation 이름으로 학습 입력 구조를 복원한다.

    Taylor / Chebyshev
        [N, 1, degree+1]

    Fourier
        [N, 2, harmonics+1]
        channel 0: a0, cos coefficients
        channel 1: b0=0, sin coefficients

    Padé
        [N, 2, order+1]
        channel 0: numerator
        channel 1: denominator
    """
    lowered = representation_name.lower()

    order = representation_order(
        lowered,
        20,
    )

    channels = (
        2
        if (
            "fourier" in lowered
            or "pade" in lowered
        )
        else 1
    )

    default_length = order + 1

    statistics = np.asarray(
        normalization_mean
    )

    statistics_size = int(
        statistics.size
    )

    if (
        statistics_size
        == channels * default_length
    ):
        length = default_length

    elif (
        statistics_size > channels
        and statistics_size % channels == 0
    ):
        length = (
            statistics_size // channels
        )

    else:
        length = default_length

    return channels, length


def resize_structured_features(
    values: np.ndarray,
    expected_layout: Tuple[int, int],
) -> np.ndarray:
    """
    입력을 [N,C,L]로 변환한 뒤 crop/pad한다.
    """
    channels, length = expected_layout

    values = sanitize_coefficients(
        values
    )

    if values.ndim == 1:
        values = values[
            None,
            None,
            :
        ]

    elif values.ndim == 2:
        values = values[
            :,
            None,
            :
        ]

    elif values.ndim != 3:
        raise ValueError(
            "Representation tensor must be 1D, 2D or 3D. "
            f"Received shape={values.shape}"
        )

    # [N,L,C]로 들어온 경우 [N,C,L]로 교정
    if (
        values.shape[1] != channels
        and values.shape[2] == channels
    ):
        values = np.transpose(
            values,
            (0, 2, 1),
        )

    output = np.zeros(
        (
            len(values),
            channels,
            length,
        ),
        dtype=np.float64,
    )

    copied_channels = min(
        channels,
        values.shape[1],
    )

    copied_length = min(
        length,
        values.shape[2],
    )

    output[
        :,
        :copied_channels,
        :copied_length,
    ] = values[
        :,
        :copied_channels,
        :copied_length,
    ]

    return output.astype(
        np.float32
    )


def reshape_checkpoint_stat(
    statistic: np.ndarray,
    feature_layout: Tuple[int, int],
    statistic_name: str,
) -> np.ndarray:
    """
    norm_mean / norm_std를 [C,L] 구조로 복구한다.
    """
    channels, length = feature_layout

    if torch.is_tensor(statistic):
        statistic = (
            statistic
            .detach()
            .cpu()
            .numpy()
        )

    statistic = np.asarray(
        statistic,
        dtype=np.float32,
    )

    statistic = np.squeeze(
        statistic
    )

    if statistic.ndim == 0:
        return statistic.reshape(
            1,
            1,
        )

    if statistic.shape == (
        channels,
        length,
    ):
        return statistic

    if statistic.size == (
        channels * length
    ):
        return statistic.reshape(
            channels,
            length,
        )

    # 위치별 통계를 채널들이 공유하는 경우
    if statistic.size == length:
        return statistic.reshape(
            1,
            length,
        )

    # 채널별 scalar 통계
    if statistic.size == channels:
        return statistic.reshape(
            channels,
            1,
        )

    if statistic.size == 1:
        return statistic.reshape(
            1,
            1,
        )

    raise ValueError(
        f"{statistic_name} shape={statistic.shape} cannot "
        f"broadcast to representation layout="
        f"{(channels, length)}"
    )


def normalize_structured_features(
    features: np.ndarray,
    normalization_mean: np.ndarray,
    normalization_std: np.ndarray,
) -> np.ndarray:
    """
    [N,C,L] 입력을 checkpoint 통계로 정규화한다.
    """
    feature_layout = (
        features.shape[1],
        features.shape[2],
    )

    mean = reshape_checkpoint_stat(
        normalization_mean,
        feature_layout,
        "norm_mean",
    )

    std = reshape_checkpoint_stat(
        normalization_std,
        feature_layout,
        "norm_std",
    )

    std = np.where(
        np.abs(std) > 1e-12,
        std,
        1.0,
    )

    normalized = (
        features.astype(
            np.float32,
            copy=False,
        )
        - mean
    ) / std

    return normalized.astype(
        np.float32,
        copy=False,
    )


def build_local_representation_v2(
    specification: Dict[str, np.ndarray],
    centers: np.ndarray,
    representation_name: str,
    expected_layout: Tuple[int, int],
) -> np.ndarray:
    """
    기존 local checkpoint가 학습한 structured 입력 형태로 생성한다.

    출력:
        Taylor/Chebyshev : [N,1,L]
        Fourier/Padé     : [N,2,L]
    """
    lowered = representation_name.lower()

    channels, length = expected_layout

    # ========================================================
    # Fourier
    # ========================================================

    if "fourier" in lowered:
        harmonics = max(
            0,
            length - 1,
        )

        sample_count = max(
            128,
            4 * harmonics + 4,
        )

        local_u = np.linspace(
            -0.5,
            0.5,
            sample_count,
            endpoint=False,
            dtype=np.float64,
        )

        x = (
            centers[:, None]
            + local_u[None, :]
        )

        values = sanitize_coefficients(
            evaluate_equation(
                specification,
                x,
            )
        )

        transform = (
            np.fft.rfft(
                values,
                axis=1,
            )
            / sample_count
        )

        cosine = np.zeros(
            (
                len(values),
                length,
            ),
            dtype=np.float64,
        )

        sine = np.zeros_like(
            cosine
        )

        available = min(
            length,
            transform.shape[1],
        )

        if available > 0:
            # DC coefficient
            cosine[:, 0] = (
                transform[:, 0].real
            )

        if available > 1:
            cosine[
                :,
                1:available,
            ] = (
                2.0
                * transform[
                    :,
                    1:available,
                ].real
            )

            sine[
                :,
                1:available,
            ] = (
                -2.0
                * transform[
                    :,
                    1:available,
                ].imag
            )

        structured = np.stack(
            [
                cosine,
                sine,
            ],
            axis=1,
        )

        return resize_structured_features(
            structured,
            expected_layout,
        )

    # ========================================================
    # Taylor / Chebyshev / Padé용 local approximation
    # ========================================================

    if "pade" in lowered:
        order = max(
            1,
            length - 1,
        )

        approximation_degree = (
            2 * order
        )

    else:
        order = max(
            0,
            length - 1,
        )

        approximation_degree = order

    sample_count = max(
        129,
        2 * approximation_degree + 33,
    )

    (
        local_u,
        cheb_pseudoinverse,
        conversion,
    ) = approximation_matrices(
        approximation_degree,
        sample_count,
    )

    values = sanitize_coefficients(
        evaluate_equation(
            specification,
            centers[:, None]
            + local_u[None, :],
        )
    )

    chebyshev_coefficients = (
        values
        @ cheb_pseudoinverse.T
    )

    # ========================================================
    # Chebyshev
    # ========================================================

    if (
        "cheb" in lowered
        or "chebyshev" in lowered
    ):
        structured = (
            chebyshev_coefficients[
                :,
                :length,
            ][
                :,
                None,
                :
            ]
        )

        return resize_structured_features(
            structured,
            expected_layout,
        )

    # Chebyshev basis t=2u -> power basis u
    power_t = (
        chebyshev_coefficients
        @ conversion.T
    )

    power_u = (
        power_t
        * (
            2.0
            ** np.arange(
                approximation_degree + 1
            )
        )[None, :]
    )

    # ========================================================
    # Padé
    # ========================================================

    if "pade" in lowered:
        numerators = np.zeros(
            (
                len(power_u),
                length,
            ),
            dtype=np.float64,
        )

        denominators = np.zeros_like(
            numerators
        )

        for row_index, row in enumerate(
            power_u
        ):
            (
                current_numerator,
                current_denominator,
            ) = pade_from_taylor(
                row,
                order,
            )

            numerator_count = min(
                length,
                len(current_numerator),
            )

            denominator_count = min(
                length,
                len(current_denominator),
            )

            numerators[
                row_index,
                :numerator_count,
            ] = current_numerator[
                :numerator_count
            ]

            denominators[
                row_index,
                :denominator_count,
            ] = current_denominator[
                :denominator_count
            ]

        structured = np.stack(
            [
                sanitize_coefficients(
                    numerators
                ),
                sanitize_coefficients(
                    denominators
                ),
            ],
            axis=1,
        )

        return resize_structured_features(
            structured,
            expected_layout,
        )

    # ========================================================
    # Taylor
    # ========================================================

    structured = (
        power_u[
            :,
            :length,
        ][
            :,
            None,
            :
        ]
    )

    return resize_structured_features(
        structured,
        expected_layout,
    )



# ============================================================
# Global interval inference
# ============================================================

def build_interval_model(
    interval_module,
    backbone: str,
    top_k: int,
    checkpoint_args: Any,
    device: torch.device,
):
    d_model = int(
        argument_value(
            checkpoint_args,
            "d_model",
            128,
        )
    )

    try:
        model = interval_module.GlobalIntervalModel(
            backbone,
            top_k,
            d_model=d_model,
        )
    except TypeError:
        model = interval_module.GlobalIntervalModel(
            backbone,
            top_k,
        )

    return model.to(device)


def predict_intervals(
    data: Dict[str, np.ndarray],
    checkpoint_path: str,
    interval_module,
    device: torch.device,
    requested_top_k: int,
    batch_size: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    str,
]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    checkpoint_args = checkpoint["args"]

    backbone = argument_value(
        checkpoint_args,
        "model",
    )
    trained_top_k = int(
        argument_value(
            checkpoint_args,
            "top_k",
            requested_top_k,
        )
    )

    model = build_interval_model(
        interval_module,
        backbone,
        trained_top_k,
        checkpoint_args,
        device,
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )
    model.eval()

    center_scale = float(
        argument_value(
            checkpoint_args,
            "center_scale",
            32.0,
        )
    )
    maximum_decode_center = float(
        argument_value(
            checkpoint_args,
            "max_decode_center",
            1e9,
        )
    )

    candidate_rows = []
    auxiliary_rows = []

    amp_enabled = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (
            device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        else torch.float16
    )

    for start in range(
        0,
        len(data["bias"]),
        batch_size,
    ):
        end = min(
            start + batch_size,
            len(data["bias"]),
        )
        batch_slice = slice(start, end)

        (
            roles,
            atoms,
            numeric_features,
            mask,
        ) = interval_module.tokenize_batch(
            data["bias"][
                batch_slice
            ].astype(np.float32),
            data["n_terms"][
                batch_slice
            ].astype(np.int64),
            data["atom_type"][
                batch_slice
            ].astype(np.int64),
            data["atom_coef"][
                batch_slice
            ].astype(np.float32),
            data["atom_p1"][
                batch_slice
            ].astype(np.float32),
            data["atom_p2"][
                batch_slice
            ].astype(np.float32),
            data["affine_a"][
                batch_slice
            ].astype(np.float32),
            data["affine_b"][
                batch_slice
            ].astype(np.float32),
        )

        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ),
        ):
            (
                predicted_z,
                confidence_logits,
                nearest_z,
            ) = model(
                torch.from_numpy(roles).to(device),
                torch.from_numpy(atoms).to(device),
                torch.from_numpy(
                    numeric_features
                ).to(device),
                torch.from_numpy(mask).to(device),
            )

        decoded_centers = (
            interval_module.z_to_center_torch(
                predicted_z.float(),
                center_scale,
                maximum_decode_center,
            )
        )

        unique_lists = (
            interval_module
            .ordered_unique_candidates(
                decoded_centers,
                confidence_logits,
                requested_top_k,
            )
        )

        nearest_auxiliary = (
            interval_module.z_to_center_torch(
                nearest_z.float(),
                center_scale,
                maximum_decode_center,
            )
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.int64)
        )

        for values, nearest_center in zip(
            unique_lists,
            nearest_auxiliary,
        ):
            candidates = [
                int(value)
                for value in values
            ]

            auxiliary_candidates = [
                int(nearest_center),
                int(nearest_center - 1),
                int(nearest_center + 1),
                int(nearest_center - 2),
                int(nearest_center + 2),
            ]

            for center in auxiliary_candidates:
                if center not in candidates:
                    candidates.append(center)

                if (
                    len(candidates)
                    >= requested_top_k
                ):
                    break

            while (
                len(candidates)
                < requested_top_k
            ):
                if candidates:
                    candidates.append(
                        candidates[-1] + 1
                    )
                else:
                    candidates.append(0)

            candidate_rows.append(
                candidates[:requested_top_k]
            )
            auxiliary_rows.append(
                nearest_center
            )

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        np.asarray(
            candidate_rows,
            dtype=np.int64,
        ),
        np.asarray(
            auxiliary_rows,
            dtype=np.int64,
        ),
        str(backbone),
    )


# ============================================================
# Local checkpoint evaluation
# ============================================================

def minimum_distance_to_any_root(
    prediction: np.ndarray,
    roots: np.ndarray,
    root_count: np.ndarray,
) -> np.ndarray:
    valid_mask = (
        np.arange(
            roots.shape[1]
        )[None, :]
        < root_count[:, None]
    )

    distances = np.where(
        valid_mask,
        np.abs(
            prediction[:, None]
            - roots
        ),
        np.inf,
    )

    return distances.min(axis=1)


def evaluate_local_checkpoint(
    data: Dict[str, np.ndarray],
    interval_centers: np.ndarray,
    checkpoint_path: str,
    train_root_module,
    device: torch.device,
    args: argparse.Namespace,
) -> Tuple[
    Dict[str, Any],
    Tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    checkpoint_args = checkpoint.get(
        "args",
        {},
    )

    representation = argument_value(
        checkpoint_args,
        "representation",
    )
    model_name = argument_value(
        checkpoint_args,
        "model",
    )

    if not representation or not model_name:
        raise KeyError(
            f"{checkpoint_path}: "
            "missing args.representation/model"
        )

    normalization_mean = checkpoint[
        "norm_mean"
    ]

    normalization_std = checkpoint[
        "norm_std"
    ]

    if torch.is_tensor(normalization_mean):
        normalization_mean = (
            normalization_mean
            .detach()
            .cpu()
            .numpy()
        )

    if torch.is_tensor(normalization_std):
        normalization_std = (
            normalization_std
            .detach()
            .cpu()
            .numpy()
        )

    normalization_mean = np.asarray(
        normalization_mean,
        dtype=np.float32,
    )

    normalization_std = np.asarray(
        normalization_std,
        dtype=np.float32,
    )

    feature_layout = infer_representation_layout(
        representation,
        normalization_mean,
    )

    print(
        "    feature layout  =",
        feature_layout,
        "norm_mean shape =",
        normalization_mean.shape,
        "norm_std shape =",
        normalization_std.shape,
    )

    model = train_root_module.build_model(
        model_name,
        representation,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )
    model.eval()

    raw_predictions = []
    refined_predictions = []
    refined_residuals = []
    raw_residuals = []

    amp_enabled = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (
            device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        else torch.float16
    )

    for start in range(
        0,
        len(interval_centers),
        args.batch_size,
    ):
        end = min(
            start + args.batch_size,
            len(interval_centers),
        )

        centers = interval_centers[
            start:end
        ]

        equation_batch_size, top_k = (
            centers.shape
        )

        base_specification = {
            key: data[key][start:end]
            for key in [
                "bias",
                "n_terms",
                "atom_type",
                "atom_coef",
                "atom_p1",
                "atom_p2",
                "affine_a",
                "affine_b",
            ]
        }

        flattened_specification = repeat_spec(
            base_specification,
            top_k,
        )

        flattened_centers = (
            centers
            .reshape(-1)
            .astype(np.float64)
        )

        local_features = build_local_representation_v2(
            specification=flattened_specification,
            centers=flattened_centers,
            representation_name=representation,
            expected_layout=feature_layout,
        )

        signed_log = getattr(
            train_root_module,
            "signed_log",
            lambda values: (
                np.sign(values)
                * np.log1p(np.abs(values))
            ),
        )

        logged_features = np.asarray(
            signed_log(local_features),
            dtype=np.float32,
        )

        model_input = normalize_structured_features(
            features=logged_features,
            normalization_mean=normalization_mean,
            normalization_std=normalization_std,
        )

        if start == 0:
            print(
                "    model input     =",
                model_input.shape,
            )

        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ),
        ):
            output = model(
                torch.from_numpy(
                    model_input
                ).to(device)
            )

            predicted_mu = (
                output[0]
                if isinstance(
                    output,
                    (tuple, list),
                )
                else output
            )

        predicted_u = (
            predicted_mu
            .float()
            .cpu()
            .numpy()
            .reshape(
                len(model_input),
                -1,
            )[:, 0]
        )

        predicted_u = np.clip(
            predicted_u,
            -0.5,
            0.5,
        )

        initial_x = (
            flattened_centers
            + predicted_u
        )

        repeated_valid_lo = np.repeat(
            data["valid_x_lo"][start:end],
            top_k,
        )
        repeated_valid_hi = np.repeat(
            data["valid_x_hi"][start:end],
            top_k,
        )

        initial_residual = safe_residual(
            evaluate_equation(
                flattened_specification,
                initial_x,
            )
        )

        (
            refined_x,
            refined_residual,
        ) = refine_candidates(
            specification=flattened_specification,
            initial_x=initial_x,
            centers=flattened_centers,
            valid_lo=repeated_valid_lo,
            valid_hi=repeated_valid_hi,
            newton_iters=args.newton_iters,
            grid_points=args.grid_points,
            residual_tol=args.residual_tol,
        )

        initial_x_matrix = initial_x.reshape(
            equation_batch_size,
            top_k,
        )
        initial_residual_matrix = (
            initial_residual.reshape(
                equation_batch_size,
                top_k,
            )
        )

        refined_x_matrix = refined_x.reshape(
            equation_batch_size,
            top_k,
        )
        refined_residual_matrix = (
            refined_residual.reshape(
                equation_batch_size,
                top_k,
            )
        )

        row_indices = np.arange(
            equation_batch_size
        )

        # raw baseline은 refinement 전 residual로 선택한다.
        raw_candidate_index = np.argmin(
            initial_residual_matrix,
            axis=1,
        )

        # refined final은 refinement 후 residual로 선택한다.
        refined_candidate_index = np.argmin(
            refined_residual_matrix,
            axis=1,
        )

        raw_predictions.append(
            initial_x_matrix[
                row_indices,
                raw_candidate_index,
            ]
        )
        raw_residuals.append(
            initial_residual_matrix[
                row_indices,
                raw_candidate_index,
            ]
        )

        refined_predictions.append(
            refined_x_matrix[
                row_indices,
                refined_candidate_index,
            ]
        )
        refined_residuals.append(
            refined_residual_matrix[
                row_indices,
                refined_candidate_index,
            ]
        )

    raw_prediction = np.concatenate(
        raw_predictions
    )
    refined_prediction = np.concatenate(
        refined_predictions
    )
    raw_residual = np.concatenate(
        raw_residuals
    )
    refined_residual = np.concatenate(
        refined_residuals
    )

    target = data["root_nearest"]

    raw_error = np.abs(
        raw_prediction - target
    )
    refined_error = np.abs(
        refined_prediction - target
    )

    any_root_distance = (
        minimum_distance_to_any_root(
            refined_prediction,
            data["roots_all"],
            data["root_count"],
        )
    )

    finite_refined_residual = np.where(
        np.isfinite(refined_residual),
        refined_residual,
        np.nan,
    )

    metric = {
        "representation": representation,
        "local_model": model_name,
        "local_checkpoint": str(
            Path(
                checkpoint_path
            ).expanduser().resolve()
        ),
        "checkpoint_epoch": int(
            checkpoint.get("epoch", -1)
        ),
        "n": len(refined_prediction),

        "raw_mae": float(
            raw_error.mean()
        ),
        "refined_mae": float(
            refined_error.mean()
        ),

        "raw_acc_1e-2": float(
            (raw_error < 1e-2).mean()
        ),
        "raw_acc_1e-3": float(
            (raw_error < 1e-3).mean()
        ),
        "raw_acc_1e-4": float(
            (raw_error < 1e-4).mean()
        ),

        "refined_acc_1e-2": float(
            (refined_error < 1e-2).mean()
        ),
        "refined_acc_1e-3": float(
            (refined_error < 1e-3).mean()
        ),
        "refined_acc_1e-4": float(
            (refined_error < 1e-4).mean()
        ),
        "refined_acc_1e-6": float(
            (refined_error < 1e-6).mean()
        ),

        "any_root_acc_1e-3": float(
            (any_root_distance < 1e-3).mean()
        ),
        "any_root_acc_1e-6": float(
            (any_root_distance < 1e-6).mean()
        ),

        "raw_residual_success_1e-10": float(
            (
                raw_residual
                <= args.residual_tol
            ).mean()
        ),
        "residual_success_1e-10": float(
            (
                refined_residual
                <= args.residual_tol
            ).mean()
        ),

        "median_residual": float(
            np.nanmedian(
                finite_refined_residual
            )
        ),
        "mean_finite_residual": float(
            np.nanmean(
                np.minimum(
                    finite_refined_residual,
                    1e100,
                )
            )
        ),
    }

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        metric,
        (
            raw_prediction,
            refined_prediction,
            refined_residual,
        ),
    )


# ============================================================
# CLI and reporting
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        required=True,
    )
    parser.add_argument(
        "--interval-checkpoint-root",
        required=True,
    )
    parser.add_argument(
        "--interval-train-code",
        required=True,
    )
    parser.add_argument(
        "--local-checkpoint-root",
        required=True,
    )
    parser.add_argument(
        "--train-root-code",
        required=True,
    )
    parser.add_argument(
        "--out-dir",
        required=True,
    )

    parser.add_argument(
        "--interval-include",
        default=None,
        help="global checkpoint path regex",
    )
    parser.add_argument(
        "--local-include",
        default=None,
        help="local checkpoint path regex",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--interval-batch-size",
        type=int,
        default=4096,
    )

    # 한 batch에 실제 local 후보 수는
    # batch-size * top-k이다.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="0이면 전체 test data",
    )
    parser.add_argument(
        "--device",
        default="cuda",
    )

    parser.add_argument(
        "--newton-iters",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--grid-points",
        type=int,
        default=129,
    )
    parser.add_argument(
        "--residual-tol",
        type=float,
        default=1e-10,
    )

    parser.add_argument(
        "--save-predictions",
        action="store_true",
    )

    return parser.parse_args()


def write_csv(
    path: Path,
    rows: List[Dict[str, Any]],
) -> None:
    if not rows:
        return

    preferred = [
        "rank",
        "interval_model",
        "representation",
        "local_model",
        "n",
        "topk_interval_hit",
        "raw_mae",
        "refined_mae",
        "raw_acc_1e-3",
        "refined_acc_1e-3",
        "refined_acc_1e-4",
        "any_root_acc_1e-6",
        "raw_residual_success_1e-10",
        "residual_success_1e-10",
        "median_residual",
        "elapsed_seconds",
        "interval_checkpoint",
        "local_checkpoint",
    ]

    all_fields = {
        key
        for row in rows
        for key in row
    }

    fieldnames = [
        key
        for key in preferred
        if key in all_fields
    ] + sorted(
        all_fields - set(preferred)
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    output_dir = Path(
        args.out_dir
    ).expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        args.device.startswith("cuda")
        and torch.cuda.is_available()
    ):
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    interval_module = import_module_from_path(
        args.interval_train_code,
        "global_interval_runtime",
    )

    train_root_module = import_module_from_path(
        args.train_root_code,
        "train_root_runtime",
    )

    test_files = discover_test_shards(
        args.data_dir
    )

    data = load_test_data(
        test_files,
        max_samples=args.max_samples,
    )

    interval_checkpoints = discover_checkpoints(
        args.interval_checkpoint_root,
        args.interval_include,
    )
    local_checkpoints = discover_checkpoints(
        args.local_checkpoint_root,
        args.local_include,
    )

    print("=" * 80)
    print("GLOBAL INTERVAL -> LOCAL REGRESSION -> REFINEMENT")
    print("Test files           =", test_files)
    print("Samples              =", len(data["bias"]))
    print(
        "Interval checkpoints =",
        len(interval_checkpoints),
    )
    print(
        "Local checkpoints    =",
        len(local_checkpoints),
    )
    print("Top-K                =", args.top_k)
    print("Device               =", device)
    print("Newton iterations    =", args.newton_iters)
    print("Grid points          =", args.grid_points)
    print("Residual tolerance   =", args.residual_tol)
    print("Output               =", output_dir)
    print("=" * 80)

    summary_rows = []

    for interval_checkpoint in interval_checkpoints:
        print(
            "\n[INTERVAL]",
            interval_checkpoint,
        )

        (
            interval_centers,
            nearest_auxiliary,
            interval_backbone,
        ) = predict_intervals(
            data=data,
            checkpoint_path=interval_checkpoint,
            interval_module=interval_module,
            device=device,
            requested_top_k=args.top_k,
            batch_size=args.interval_batch_size,
        )

        true_centers = data["target_centers"]
        true_mask = data["target_mask"]

        topk_hit = np.asarray(
            [
                any(
                    int(candidate)
                    in set(
                        true_centers[row][
                            true_mask[row]
                        ].tolist()
                    )
                    for candidate
                    in interval_centers[row]
                )
                for row in range(
                    len(interval_centers)
                )
            ],
            dtype=bool,
        )

        interval_run_name = safe_name(
            Path(interval_checkpoint).parent.name
        )

        np.savez(
            output_dir
            / (
                "interval_candidates_"
                f"{interval_run_name}.npz"
            ),
            centers=interval_centers,
            nearest_auxiliary=nearest_auxiliary,
            topk_hit=topk_hit,
            equation_id=data["equation_id"],
        )

        print(
            "  backbone       =",
            interval_backbone,
        )
        print(
            "  top-k hit rate =",
            float(topk_hit.mean()),
        )

        for local_checkpoint in local_checkpoints:
            started = time.time()

            print(
                "  [LOCAL]",
                local_checkpoint,
            )

            try:
                metric, predictions = (
                    evaluate_local_checkpoint(
                        data=data,
                        interval_centers=(
                            interval_centers
                        ),
                        checkpoint_path=(
                            local_checkpoint
                        ),
                        train_root_module=(
                            train_root_module
                        ),
                        device=device,
                        args=args,
                    )
                )

                metric.update(
                    {
                        "interval_model": (
                            interval_backbone
                        ),
                        "interval_checkpoint": str(
                            Path(
                                interval_checkpoint
                            ).resolve()
                        ),
                        "topk_interval_hit": float(
                            topk_hit.mean()
                        ),
                        "elapsed_seconds": (
                            time.time() - started
                        ),
                    }
                )

                summary_rows.append(metric)

                print(
                    "    representation =",
                    metric["representation"],
                )
                print(
                    "    local model     =",
                    metric["local_model"],
                )
                print(
                    "    raw acc@1e-3    =",
                    metric["raw_acc_1e-3"],
                )
                print(
                    "    refined @1e-3   =",
                    metric[
                        "refined_acc_1e-3"
                    ],
                )
                print(
                    "    any root @1e-6  =",
                    metric[
                        "any_root_acc_1e-6"
                    ],
                )
                print(
                    "    residual <=tol  =",
                    metric[
                        "residual_success_1e-10"
                    ],
                )

                if args.save_predictions:
                    local_run_name = safe_name(
                        Path(
                            local_checkpoint
                        ).parent.name
                    )

                    np.savez(
                        output_dir
                        / (
                            f"pred_{interval_run_name}"
                            f"__{local_run_name}.npz"
                        ),
                        raw=predictions[0],
                        refined=predictions[1],
                        residual=predictions[2],
                        target=data["root_nearest"],
                        equation_id=data["equation_id"],
                        template_id=data["template_id"],
                    )

            except Exception as exception:
                print(
                    "    FAILED:",
                    type(exception).__name__,
                    str(exception),
                )

                summary_rows.append(
                    {
                        "interval_model": (
                            interval_backbone
                        ),
                        "interval_checkpoint": str(
                            Path(
                                interval_checkpoint
                            ).resolve()
                        ),
                        "local_checkpoint": str(
                            Path(
                                local_checkpoint
                            ).resolve()
                        ),
                        "error": (
                            f"{type(exception).__name__}: "
                            f"{exception}"
                        ),
                        "elapsed_seconds": (
                            time.time() - started
                        ),
                    }
                )

    valid_rows = [
        row
        for row in summary_rows
        if "residual_success_1e-10" in row
    ]

    invalid_rows = [
        row
        for row in summary_rows
        if "residual_success_1e-10" not in row
    ]

    valid_rows.sort(
        key=lambda row: (
            -float(
                row.get(
                    "residual_success_1e-10",
                    -1.0,
                )
            ),
            -float(
                row.get(
                    "any_root_acc_1e-6",
                    -1.0,
                )
            ),
            -float(
                row.get(
                    "refined_acc_1e-3",
                    -1.0,
                )
            ),
        )
    )

    for rank, row in enumerate(
        valid_rows,
        1,
    ):
        row["rank"] = rank

    final_rows = valid_rows + invalid_rows

    (
        output_dir
        / "pipeline_summary.json"
    ).write_text(
        json.dumps(
            final_rows,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    write_csv(
        output_dir
        / "pipeline_summary.csv",
        final_rows,
    )

    print("\n" + "=" * 80)
    print("TOP RESULTS")

    for row in valid_rows[:20]:
        print(
            f'{row["rank"]:>2}  '
            f'{row["interval_model"]:<18} '
            f'{row["representation"]:<12} '
            f'{row["local_model"]:<18} '
            f'topK={row["topk_interval_hit"]:.5f} '
            f'raw@1e-3={row["raw_acc_1e-3"]:.5f} '
            f'refined@1e-3={row["refined_acc_1e-3"]:.5f} '
            f'any@1e-6={row["any_root_acc_1e-6"]:.5f} '
            f'resid={row["residual_success_1e-10"]:.5f}'
        )

    print(
        "CSV :",
        output_dir / "pipeline_summary.csv",
    )
    print(
        "JSON:",
        output_dir / "pipeline_summary.json",
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
