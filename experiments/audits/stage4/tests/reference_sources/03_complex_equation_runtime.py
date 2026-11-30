#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exact runtime for product/composition OOD equation families.

The existing global interval checkpoint only understands the original additive
11-atom grammar.  Extended datasets therefore store two descriptions:

1) bias/n_terms/atom_* : a degree-5 polynomial proxy used ONLY by the frozen
   global interval model.
2) equation_kind/complex_family_id/complex_params : the exact product or
   composition equation used for local representation construction,
   refinement, residual validation, and root labels.

This module implements the exact second description.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


PARAM_COUNT = 16
BASE_DOMAIN = (-3.0, 3.0)

# Family groups for analysis.
GROUP_PRODUCT = 1
GROUP_COMPOSITION = 2
GROUP_MIXED = 3


@dataclass(frozen=True)
class FamilyInfo:
    local_id: int
    key: str
    group: int
    symbolic: str
    parameter_names: Tuple[str, ...]


FAMILIES: Tuple[FamilyInfo, ...] = (
    FamilyInfo(0, "damped_cos", GROUP_PRODUCT,
               "A*exp(-alpha*z)*cos(omega*z+phi)-target",
               ("A", "alpha", "omega", "phi", "target")),
    FamilyInfo(1, "damped_sin", GROUP_PRODUCT,
               "A*exp(-alpha*z)*sin(omega*z+phi)-target",
               ("A", "alpha", "omega", "phi", "target")),
    FamilyInfo(2, "damped_cos_plus_cos", GROUP_MIXED,
               "A*exp(-alpha*z)*cos(w1*z+p1)+B*cos(w2*z+p2)-target",
               ("A", "B", "alpha", "w1", "w2", "p1", "p2", "target")),
    FamilyInfo(3, "exp_cosh_product", GROUP_PRODUCT,
               "offset+B*exp(-alpha*z)*cosh(m*z)-target",
               ("offset", "B", "alpha", "m", "target")),
    FamilyInfo(4, "linear_tanh", GROUP_COMPOSITION,
               "k*z+A*tanh(beta*z+phi)-target",
               ("k", "A", "beta", "phi", "target")),
    FamilyInfo(5, "tanh_only", GROUP_COMPOSITION,
               "A*tanh(beta*z+phi)-target",
               ("A", "beta", "phi", "target")),
    FamilyInfo(6, "arrhenius_reciprocal", GROUP_COMPOSITION,
               "A*exp(-E/(q+z))-target",
               ("A", "E", "q", "target")),
    FamilyInfo(7, "exp_of_sin", GROUP_COMPOSITION,
               "A*exp(beta*sin(omega*z+phi))-target",
               ("A", "beta", "omega", "phi", "target")),
    FamilyInfo(8, "sin_of_exp", GROUP_COMPOSITION,
               "A*sin(beta*exp(gamma*z)+phi)-target",
               ("A", "beta", "gamma", "phi", "target")),
    FamilyInfo(9, "tanh_of_cubic", GROUP_COMPOSITION,
               "A*tanh(beta*(z+q*z^3)+phi)-target",
               ("A", "beta", "q", "phi", "target")),
    FamilyInfo(10, "softplus", GROUP_COMPOSITION,
               "A*log(1+exp(beta*z+phi))-target",
               ("A", "beta", "phi", "target")),
    FamilyInfo(11, "cos_of_sqrt", GROUP_COMPOSITION,
               "A*cos(omega*sqrt(1+gamma*z)+phi)-target",
               ("A", "omega", "gamma", "phi", "target")),
    FamilyInfo(12, "tanh_of_sin", GROUP_COMPOSITION,
               "A*tanh(beta*sin(omega*z+phi))-target",
               ("A", "beta", "omega", "phi", "target")),
    FamilyInfo(13, "sin_of_tanh", GROUP_COMPOSITION,
               "A*sin(beta*tanh(gamma*z)+phi)-target",
               ("A", "beta", "gamma", "phi", "target")),
    FamilyInfo(14, "rational_exp_product", GROUP_PRODUCT,
               "A*exp(-alpha*z)/(1+beta*z^2)-target",
               ("A", "alpha", "beta", "target")),
    FamilyInfo(15, "linear_plus_damped_sin", GROUP_MIXED,
               "k*z+A*exp(-alpha*z)*sin(omega*z+phi)-target",
               ("k", "A", "alpha", "omega", "phi", "target")),
    FamilyInfo(16, "sqrt_exp_product", GROUP_PRODUCT,
               "A*sqrt(1+gamma*z)*exp(-alpha*z)-target",
               ("A", "alpha", "gamma", "target")),
    FamilyInfo(17, "exp_of_rational", GROUP_COMPOSITION,
               "A*exp(-E/(1+beta*z^2))-target",
               ("A", "E", "beta", "target")),
    FamilyInfo(18, "polynomial_cos_product", GROUP_PRODUCT,
               "A*(z+q*z^2)*cos(omega*z+phi)-target",
               ("A", "q", "omega", "phi", "target")),
    FamilyInfo(19, "exp_tanh_product", GROUP_PRODUCT,
               "A*exp(-alpha*z)*tanh(beta*z+phi)-target",
               ("A", "alpha", "beta", "phi", "target")),
)

FAMILY_BY_ID: Dict[int, FamilyInfo] = {item.local_id: item for item in FAMILIES}
FAMILY_BY_KEY: Dict[str, FamilyInfo] = {item.key: item for item in FAMILIES}


def safe_exp(x):
    return np.exp(np.clip(x, -60.0, 60.0))


def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    positive = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def sech2(x):
    t = np.tanh(np.clip(x, -40.0, 40.0))
    return 1.0 - t * t


def _reshape_params(params: np.ndarray, ndim: int) -> np.ndarray:
    params = np.asarray(params, dtype=np.float64)
    return params.reshape((params.shape[0], params.shape[1]) + (1,) * (ndim - 1))


def evaluate_base(
    family_id: np.ndarray,
    params: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Evaluate exact base equation g(z). z shape is [N] or [N,K,...]."""
    z = np.asarray(z, dtype=np.float64)
    family_id = np.asarray(family_id, dtype=np.int64).reshape(-1)
    if z.shape[0] != family_id.shape[0]:
        raise ValueError(f"row mismatch: z={z.shape}, family_id={family_id.shape}")

    p = _reshape_params(params, z.ndim)
    out = np.full_like(z, np.nan, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for fid in np.unique(family_id):
            rows = family_id == fid
            if not rows.any():
                continue
            q = p[rows]
            x = z[rows]

            if fid == 0:
                A, alpha, omega, phi, target = [q[:, i] for i in range(5)]
                value = A * safe_exp(-alpha * x) * np.cos(omega * x + phi) - target
            elif fid == 1:
                A, alpha, omega, phi, target = [q[:, i] for i in range(5)]
                value = A * safe_exp(-alpha * x) * np.sin(omega * x + phi) - target
            elif fid == 2:
                A, B, alpha, w1, w2, p1, p2, target = [q[:, i] for i in range(8)]
                value = (
                    A * safe_exp(-alpha * x) * np.cos(w1 * x + p1)
                    + B * np.cos(w2 * x + p2)
                    - target
                )
            elif fid == 3:
                offset, B, alpha, m, target = [q[:, i] for i in range(5)]
                value = (
                    offset
                    + B * safe_exp(-alpha * x) * np.cosh(np.clip(m * x, -30.0, 30.0))
                    - target
                )
            elif fid == 4:
                k, A, beta, phi, target = [q[:, i] for i in range(5)]
                value = k * x + A * np.tanh(beta * x + phi) - target
            elif fid == 5:
                A, beta, phi, target = [q[:, i] for i in range(4)]
                value = A * np.tanh(beta * x + phi) - target
            elif fid == 6:
                A, E, base_q, target = [q[:, i] for i in range(4)]
                value = A * safe_exp(-E / (base_q + x)) - target
            elif fid == 7:
                A, beta, omega, phi, target = [q[:, i] for i in range(5)]
                value = A * safe_exp(beta * np.sin(omega * x + phi)) - target
            elif fid == 8:
                A, beta, gamma, phi, target = [q[:, i] for i in range(5)]
                inner_exp = safe_exp(gamma * x)
                value = A * np.sin(beta * inner_exp + phi) - target
            elif fid == 9:
                A, beta, cubic_q, phi, target = [q[:, i] for i in range(5)]
                h = x + cubic_q * x**3
                value = A * np.tanh(beta * h + phi) - target
            elif fid == 10:
                A, beta, phi, target = [q[:, i] for i in range(4)]
                value = A * softplus(beta * x + phi) - target
            elif fid == 11:
                A, omega, gamma, phi, target = [q[:, i] for i in range(5)]
                root_arg = np.maximum(1.0 + gamma * x, 0.0)
                value = A * np.cos(omega * np.sqrt(root_arg) + phi) - target
            elif fid == 12:
                A, beta, omega, phi, target = [q[:, i] for i in range(5)]
                value = A * np.tanh(beta * np.sin(omega * x + phi)) - target
            elif fid == 13:
                A, beta, gamma, phi, target = [q[:, i] for i in range(5)]
                value = A * np.sin(beta * np.tanh(gamma * x) + phi) - target
            elif fid == 14:
                A, alpha, beta, target = [q[:, i] for i in range(4)]
                value = A * safe_exp(-alpha * x) / (1.0 + beta * x**2) - target
            elif fid == 15:
                k, A, alpha, omega, phi, target = [q[:, i] for i in range(6)]
                value = k * x + A * safe_exp(-alpha * x) * np.sin(omega * x + phi) - target
            elif fid == 16:
                A, alpha, gamma, target = [q[:, i] for i in range(4)]
                root_arg = np.maximum(1.0 + gamma * x, 0.0)
                value = A * np.sqrt(root_arg) * safe_exp(-alpha * x) - target
            elif fid == 17:
                A, E, beta, target = [q[:, i] for i in range(4)]
                denom = 1.0 + beta * x**2
                value = A * safe_exp(-E / denom) - target
            elif fid == 18:
                A, poly_q, omega, phi, target = [q[:, i] for i in range(5)]
                poly = x + poly_q * x**2
                value = A * poly * np.cos(omega * x + phi) - target
            elif fid == 19:
                A, alpha, beta, phi, target = [q[:, i] for i in range(5)]
                value = A * safe_exp(-alpha * x) * np.tanh(beta * x + phi) - target
            else:
                raise ValueError(f"Unknown complex family id: {fid}")

            out[rows] = value

    return out


def derivative_base(
    family_id: np.ndarray,
    params: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Analytic dg/dz for exact base equations."""
    z = np.asarray(z, dtype=np.float64)
    family_id = np.asarray(family_id, dtype=np.int64).reshape(-1)
    p = _reshape_params(params, z.ndim)
    out = np.full_like(z, np.nan, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for fid in np.unique(family_id):
            rows = family_id == fid
            if not rows.any():
                continue
            q = p[rows]
            x = z[rows]

            if fid == 0:
                A, alpha, omega, phi = [q[:, i] for i in range(4)]
                angle = omega * x + phi
                envelope = A * safe_exp(-alpha * x)
                value = envelope * (-alpha * np.cos(angle) - omega * np.sin(angle))
            elif fid == 1:
                A, alpha, omega, phi = [q[:, i] for i in range(4)]
                angle = omega * x + phi
                envelope = A * safe_exp(-alpha * x)
                value = envelope * (-alpha * np.sin(angle) + omega * np.cos(angle))
            elif fid == 2:
                A, B, alpha, w1, w2, p1, p2 = [q[:, i] for i in range(7)]
                a1 = w1 * x + p1
                a2 = w2 * x + p2
                value = (
                    A * safe_exp(-alpha * x) * (-alpha * np.cos(a1) - w1 * np.sin(a1))
                    - B * w2 * np.sin(a2)
                )
            elif fid == 3:
                _, B, alpha, m = [q[:, i] for i in range(4)]
                mx = np.clip(m * x, -30.0, 30.0)
                value = B * safe_exp(-alpha * x) * (m * np.sinh(mx) - alpha * np.cosh(mx))
            elif fid == 4:
                k, A, beta, phi = [q[:, i] for i in range(4)]
                value = k + A * beta * sech2(beta * x + phi)
            elif fid == 5:
                A, beta, phi = [q[:, i] for i in range(3)]
                value = A * beta * sech2(beta * x + phi)
            elif fid == 6:
                A, E, base_q = [q[:, i] for i in range(3)]
                denom = base_q + x
                raw = A * safe_exp(-E / denom)
                value = raw * E / (denom**2)
            elif fid == 7:
                A, beta, omega, phi = [q[:, i] for i in range(4)]
                angle = omega * x + phi
                raw = A * safe_exp(beta * np.sin(angle))
                value = raw * beta * omega * np.cos(angle)
            elif fid == 8:
                A, beta, gamma, phi = [q[:, i] for i in range(4)]
                inner_exp = safe_exp(gamma * x)
                angle = beta * inner_exp + phi
                value = A * np.cos(angle) * beta * gamma * inner_exp
            elif fid == 9:
                A, beta, cubic_q, phi = [q[:, i] for i in range(4)]
                h = x + cubic_q * x**3
                value = A * sech2(beta * h + phi) * beta * (1.0 + 3.0 * cubic_q * x**2)
            elif fid == 10:
                A, beta, phi = [q[:, i] for i in range(3)]
                value = A * beta * sigmoid(beta * x + phi)
            elif fid == 11:
                A, omega, gamma, phi = [q[:, i] for i in range(4)]
                root_arg = 1.0 + gamma * x
                sqrt_arg = np.sqrt(np.maximum(root_arg, 1e-15))
                angle = omega * sqrt_arg + phi
                value = -A * np.sin(angle) * omega * gamma / (2.0 * sqrt_arg)
                value = np.where(root_arg > 0.0, value, np.nan)
            elif fid == 12:
                A, beta, omega, phi = [q[:, i] for i in range(4)]
                angle = omega * x + phi
                value = A * sech2(beta * np.sin(angle)) * beta * omega * np.cos(angle)
            elif fid == 13:
                A, beta, gamma, phi = [q[:, i] for i in range(4)]
                t = np.tanh(gamma * x)
                value = A * np.cos(beta * t + phi) * beta * gamma * sech2(gamma * x)
            elif fid == 14:
                A, alpha, beta = [q[:, i] for i in range(3)]
                denom = 1.0 + beta * x**2
                raw = A * safe_exp(-alpha * x) / denom
                value = raw * (-alpha - (2.0 * beta * x) / denom)
            elif fid == 15:
                k, A, alpha, omega, phi = [q[:, i] for i in range(5)]
                angle = omega * x + phi
                value = k + A * safe_exp(-alpha * x) * (
                    -alpha * np.sin(angle) + omega * np.cos(angle)
                )
            elif fid == 16:
                A, alpha, gamma = [q[:, i] for i in range(3)]
                root_arg = 1.0 + gamma * x
                sqrt_arg = np.sqrt(np.maximum(root_arg, 1e-15))
                value = A * safe_exp(-alpha * x) * (
                    gamma / (2.0 * sqrt_arg) - alpha * sqrt_arg
                )
                value = np.where(root_arg > 0.0, value, np.nan)
            elif fid == 17:
                A, E, beta = [q[:, i] for i in range(3)]
                denom = 1.0 + beta * x**2
                raw = A * safe_exp(-E / denom)
                value = raw * (2.0 * E * beta * x) / (denom**2)
            elif fid == 18:
                A, poly_q, omega, phi = [q[:, i] for i in range(4)]
                poly = x + poly_q * x**2
                dpoly = 1.0 + 2.0 * poly_q * x
                angle = omega * x + phi
                value = A * (dpoly * np.cos(angle) - poly * omega * np.sin(angle))
            elif fid == 19:
                A, alpha, beta, phi = [q[:, i] for i in range(4)]
                tanh_value = np.tanh(beta * x + phi)
                value = A * safe_exp(-alpha * x) * (
                    beta * sech2(beta * x + phi) - alpha * tanh_value
                )
            else:
                raise ValueError(f"Unknown complex family id: {fid}")

            out[rows] = value

    return out


def evaluate_transformed(
    family_id: np.ndarray,
    params: np.ndarray,
    affine_a: np.ndarray,
    affine_b: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    row_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    a = np.asarray(affine_a, dtype=np.float64).reshape(row_shape)
    b = np.asarray(affine_b, dtype=np.float64).reshape(row_shape)
    z = a * x + b
    return evaluate_base(family_id, params, z)


def derivative_transformed(
    family_id: np.ndarray,
    params: np.ndarray,
    affine_a: np.ndarray,
    affine_b: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    row_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    a = np.asarray(affine_a, dtype=np.float64).reshape(row_shape)
    b = np.asarray(affine_b, dtype=np.float64).reshape(row_shape)
    z = a * x + b
    return derivative_base(family_id, params, z) * a


def valid_base_domain(family_id: int, params: Sequence[float]) -> Tuple[float, float]:
    lo, hi = BASE_DOMAIN
    p = np.asarray(params, dtype=np.float64)
    if family_id == 6:
        # q + z > 0
        lo = max(lo, -float(p[2]) + 0.05)
    elif family_id == 11:
        gamma = float(p[2])
        if gamma > 0:
            lo = max(lo, -1.0 / gamma + 0.05)
        elif gamma < 0:
            hi = min(hi, -1.0 / gamma - 0.05)
    elif family_id == 16:
        gamma = float(p[2])
        if gamma > 0:
            lo = max(lo, -1.0 / gamma + 0.05)
        elif gamma < 0:
            hi = min(hi, -1.0 / gamma - 0.05)
    return float(lo), float(hi)


def _new_params() -> np.ndarray:
    return np.zeros(PARAM_COUNT, dtype=np.float64)


def sample_family(
    rng: np.random.Generator,
    family_id: int,
) -> Tuple[np.ndarray, float, float, float]:
    """Sample parameters and an injected base-domain root.

    Returns (params, injected_root, valid_lo, valid_hi).
    Target/setpoint is selected after the structural parameters, so the root is
    label-noise free while the family remains structurally OOD.
    """
    p = _new_params()

    # First sample structural parameters and a provisional valid domain.
    if family_id in (0, 1):
        p[:4] = [rng.uniform(0.5, 3.0), rng.uniform(0.03, 0.55),
                 rng.uniform(0.6, 5.0), rng.uniform(-math.pi, math.pi)]
    elif family_id == 2:
        p[:7] = [rng.uniform(0.5, 2.5), rng.uniform(0.2, 2.0),
                 rng.uniform(0.03, 0.45), rng.uniform(0.6, 4.0),
                 rng.uniform(0.6, 5.0), rng.uniform(-math.pi, math.pi),
                 rng.uniform(-math.pi, math.pi)]
    elif family_id == 3:
        p[:4] = [rng.uniform(-0.5, 0.5), rng.uniform(0.4, 2.0),
                 rng.uniform(0.03, 0.45), rng.uniform(0.2, 1.2)]
    elif family_id == 4:
        p[:4] = [rng.uniform(0.25, 2.0), rng.uniform(0.5, 2.5),
                 rng.uniform(0.3, 2.5), rng.uniform(-1.0, 1.0)]
    elif family_id == 5:
        p[:3] = [rng.uniform(0.5, 3.0), rng.uniform(0.3, 3.0),
                 rng.uniform(-1.0, 1.0)]
    elif family_id == 6:
        p[:3] = [rng.uniform(0.5, 3.0), rng.uniform(0.2, 2.5),
                 rng.uniform(1.5, 3.5)]
    elif family_id == 7:
        p[:4] = [rng.uniform(0.5, 2.5), rng.uniform(0.2, 1.3),
                 rng.uniform(0.5, 4.0), rng.uniform(-math.pi, math.pi)]
    elif family_id == 8:
        p[:4] = [rng.uniform(0.5, 2.5), rng.uniform(0.3, 2.0),
                 rng.uniform(0.08, 0.7), rng.uniform(-math.pi, math.pi)]
    elif family_id == 9:
        p[:4] = [rng.uniform(0.5, 2.5), rng.uniform(0.3, 2.0),
                 rng.uniform(-0.25, 0.25), rng.uniform(-1.0, 1.0)]
    elif family_id == 10:
        p[:3] = [rng.uniform(0.5, 2.5), rng.uniform(0.3, 2.5),
                 rng.uniform(-1.5, 1.5)]
    elif family_id == 11:
        p[:4] = [rng.uniform(0.5, 2.5), rng.uniform(0.5, 4.0),
                 rng.uniform(0.12, 0.55), rng.uniform(-math.pi, math.pi)]
    elif family_id == 12:
        p[:4] = [rng.uniform(0.5, 2.5), rng.uniform(0.5, 2.5),
                 rng.uniform(0.5, 4.0), rng.uniform(-math.pi, math.pi)]
    elif family_id == 13:
        p[:4] = [rng.uniform(0.5, 2.5), rng.uniform(0.5, 3.0),
                 rng.uniform(0.3, 2.0), rng.uniform(-math.pi, math.pi)]
    elif family_id == 14:
        p[:3] = [rng.uniform(0.5, 3.0), rng.uniform(0.03, 0.6),
                 rng.uniform(0.15, 2.0)]
    elif family_id == 15:
        p[:5] = [rng.uniform(0.15, 1.5), rng.uniform(0.4, 2.0),
                 rng.uniform(0.03, 0.5), rng.uniform(0.6, 4.5),
                 rng.uniform(-math.pi, math.pi)]
    elif family_id == 16:
        p[:3] = [rng.uniform(0.5, 2.5), rng.uniform(0.03, 0.55),
                 rng.uniform(0.12, 0.55)]
    elif family_id == 17:
        p[:3] = [rng.uniform(0.5, 3.0), rng.uniform(0.2, 2.5),
                 rng.uniform(0.15, 1.8)]
    elif family_id == 18:
        p[:4] = [rng.uniform(0.4, 2.0), rng.uniform(-0.35, 0.35),
                 rng.uniform(0.6, 4.0), rng.uniform(-math.pi, math.pi)]
    elif family_id == 19:
        p[:4] = [rng.uniform(0.5, 2.5), rng.uniform(0.03, 0.55),
                 rng.uniform(0.3, 2.5), rng.uniform(-1.0, 1.0)]
    else:
        raise ValueError(family_id)

    lo, hi = valid_base_domain(family_id, p)
    if hi - lo < 0.8:
        raise RuntimeError(f"invalid sampled domain for family {family_id}: {(lo, hi)}")

    root = float(rng.uniform(lo + 0.2, hi - 0.2))

    # Compute the family-specific target by evaluating a temporary zero-target
    # parameter vector, then store the raw structural value as the final target.
    target_index = len(FAMILY_BY_ID[family_id].parameter_names) - 1
    p[target_index] = 0.0
    raw = float(evaluate_base(
        np.array([family_id], dtype=np.int16),
        p[None, :],
        np.array([root], dtype=np.float64),
    )[0])
    p[target_index] = raw

    residual = float(abs(evaluate_base(
        np.array([family_id], dtype=np.int16),
        p[None, :],
        np.array([root], dtype=np.float64),
    )[0]))
    if not math.isfinite(residual) or residual > 1e-9:
        raise RuntimeError(f"root injection failed: family={family_id}, residual={residual}")

    return p, root, lo, hi


def family_manifest() -> List[dict]:
    return [
        {
            "local_id": item.local_id,
            "key": item.key,
            "group": item.group,
            "symbolic": item.symbolic,
            "parameter_names": list(item.parameter_names),
        }
        for item in FAMILIES
    ]