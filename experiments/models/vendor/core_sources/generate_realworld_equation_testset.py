#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
물리·화학·공학 기반 단일변수 방정식 28종으로
global interval/local regression 외부 테스트 데이터셋을 생성한다.

기본 출력:
    20 shards x 50,000 = 1,000,000 samples

분할:
    shard 00~15: train 800,000
    shard 16~17: validation 100,000
    shard 18~19: test 100,000

환경변수:
    SOURCE_DIR
    OUT_DIR
    WORKERS
    NUM_SHARDS
    PER_SHARD
    MAX_ABS_ROOT
    SEED
    COMPRESSED
    OVERWRITE

SOURCE_DIR은 기존 shell 인터페이스와 호환하기 위해 받지만,
이 스크립트는 실생활 equation template로부터 직접 생성하므로
SOURCE_DIR의 파일을 읽지는 않는다.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ============================================================
# Atom grammar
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

ATOM_NAMES = [
    "poly",
    "sin",
    "cos",
    "exp",
    "log1p",
    "inv_linear",
    "inv_quad",
    "sinh",
    "cosh",
    "atan",
    "sqrt1p",
]

MAX_TERMS = 6
MAX_ROOTS = 16
MAX_TARGETS = 16
MAX_PARAMS = 12
CENTER_SCALE = 32.0


# ============================================================
# Equation catalogue
# ============================================================

TEMPLATES = [
    (
        "damped_envelope",
        "감쇠 진동 포락선 임계시간",
        "A*exp(-lambda*z)-y=0",
        ["A", "lambda", "y", "r"],
    ),
    (
        "pendulum_torque",
        "비선형 진자-비틀림 스프링 정적 평형",
        "k*z+mgl*sin(z)-tau=0",
        ["k", "mgl", "tau", "r"],
    ),
    (
        "kepler",
        "케플러 방정식",
        "z-e*sin(z)-M=0",
        ["e", "M", "r"],
    ),
    (
        "josephson",
        "조지프슨 접합 위상 평형",
        "z+beta*sin(z)-i=0",
        ["beta", "i", "r"],
    ),
    (
        "rlc_phase",
        "비선형 RLC 위상/고조파 평형",
        "alpha*z+beta*sin(omega*z+phi)-v=0",
        ["alpha", "beta", "omega", "phi", "v", "r"],
    ),
    (
        "optical_cos",
        "광학 간섭계 위상 보정",
        "alpha*z+beta*cos(omega*z+phi)-y=0",
        ["alpha", "beta", "omega", "phi", "y", "r"],
    ),
    (
        "diode_load",
        "다이오드-저항 부하선",
        "g*z+Is*exp(z/Vt)-I0=0",
        ["g", "Is", "Vt", "I0", "r"],
    ),
    (
        "solar_cell",
        "단순 태양전지 부하 평형",
        "g*z+Is*exp(z/Vt)-Iph=0",
        ["g", "Is", "Vt", "Iph", "r"],
    ),
    (
        "arrhenius_inverseT",
        "Arrhenius 역온도 임계값",
        "A*exp(-gamma*z)-kstar=0",
        ["A", "gamma", "kstar", "r"],
    ),
    (
        "beer_lambert_leak",
        "Beer-Lambert+검출기 누설",
        "I0*exp(-kappa*z)+ell*z-Iobs=0",
        ["I0", "kappa", "ell", "Iobs", "r"],
    ),
    (
        "radiative_heat",
        "복사-대류 열평형",
        "eps_sigma*z^4+h*z-Q=0",
        ["eps_sigma", "h", "Q", "r"],
    ),
    (
        "fin_tip",
        "비선형 핀 끝단 열평형",
        "k*z+beta*z^4-Q=0",
        ["k", "beta", "Q", "r"],
    ),
    (
        "ideal_gas",
        "이상기체 부피 역산",
        "P*z-nRT=0",
        ["P", "nRT", "r"],
    ),
    (
        "vdw_reduced",
        "van der Waals 환산상태식",
        "3*p*z^3-(p+8*T)*z^2+9*z-3=0",
        ["p", "T"],
    ),
    (
        "antoine",
        "Antoine 증기압 역산",
        "A-B/(C+z)-log10P=0",
        ["A", "B", "C", "log10P", "r"],
    ),
    (
        "michaelis_menten",
        "Michaelis-Menten 기질농도 역산",
        "V*z/(K+z)-v=0",
        ["V", "K", "v", "r"],
    ),
    (
        "langmuir",
        "Langmuir 흡착압 역산",
        "theta-K*z/(1+K*z)=0",
        ["theta", "K", "r"],
    ),
    (
        "hill2",
        "Hill n=2 결합농도 역산",
        "theta-z^2/(K^2+z^2)=0",
        ["theta", "K", "r"],
    ),
    (
        "monod",
        "Monod/chemostat 기질 평형",
        "mumax*z/(Ks+z)-D=0",
        ["mumax", "Ks", "D", "r"],
    ),
    (
        "nernst_ohmic",
        "Nernst-오믹 분극 평형",
        "E0-alpha*log(1+beta*z)-R*z-V=0",
        ["E0", "alpha", "beta", "R", "V", "r"],
    ),
    (
        "colebrook_y",
        "Colebrook 변환 마찰계수",
        "y+c*ln(A+B*y)-target=0",
        ["c", "A", "B", "target", "r"],
    ),
    (
        "catenary",
        "현수선 처짐 역산",
        "cosh(alpha*z)-C=0",
        ["alpha", "C", "abs_r"],
    ),
    (
        "fin_hyperbolic",
        "열핀 쌍곡선 경계식",
        "sinh(alpha*z)-q=0",
        ["alpha", "q", "r"],
    ),
    (
        "magnetic_sinh",
        "자기 코어 B-H 축약 평형",
        "alpha*z+beta*sinh(gamma*z)-B=0",
        ["alpha", "beta", "gamma", "B", "r"],
    ),
    (
        "atan_sensor",
        "아크탄젠트 센서 교정",
        "alpha*z+beta*atan(gamma*z)-y=0",
        ["alpha", "beta", "gamma", "y", "r"],
    ),
    (
        "sqrt_sensor",
        "제곱근형 변환기 교정",
        "alpha*z+beta*sqrt(1+gamma*z)-y=0",
        ["alpha", "beta", "gamma", "y", "r"],
    ),
    (
        "lorentzian",
        "Lorentzian 반치폭/공진점",
        "1/(1+alpha*z^2)-h=0",
        ["alpha", "h", "abs_r"],
    ),
    (
        "buckling_cubic",
        "좌굴/쌍안정 정상형",
        "z^3-mu*z-F=0",
        ["mu", "F", "planted_r"],
    ),
]


@dataclass
class Sample:
    bias: float
    terms: List[Tuple[int, float, float, float]]
    roots: np.ndarray
    params: np.ndarray
    param_mask: np.ndarray
    valid_lo: float
    valid_hi: float


# ============================================================
# Atom evaluation for manufactured labels
# ============================================================

def atom_value(
    atom: int,
    p1: float,
    p2: float,
    z: float,
) -> float:
    if atom == ATOM_POLY:
        return z ** int(round(p1))
    if atom == ATOM_SIN:
        return math.sin(p1 * z + p2)
    if atom == ATOM_COS:
        return math.cos(p1 * z + p2)
    if atom == ATOM_EXP:
        return math.exp(float(np.clip(p1 * z, -700.0, 700.0)))
    if atom == ATOM_LOG1P:
        return math.log1p(p1 * z)
    if atom == ATOM_INV_LINEAR:
        return 1.0 / (1.0 + p1 * z)
    if atom == ATOM_INV_QUAD:
        return 1.0 / (1.0 + p1 * z * z)
    if atom == ATOM_SINH:
        return math.sinh(float(np.clip(p1 * z, -40.0, 40.0)))
    if atom == ATOM_COSH:
        return math.cosh(float(np.clip(p1 * z, -40.0, 40.0)))
    if atom == ATOM_ATAN:
        return math.atan(p1 * z)
    if atom == ATOM_SQRT1P:
        return math.sqrt(1.0 + p1 * z)
    raise ValueError(f"Unknown atom: {atom}")


def parameter_arrays(values: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    params = np.zeros(MAX_PARAMS, dtype=np.float64)
    mask = np.zeros(MAX_PARAMS, dtype=bool)

    if len(values) > MAX_PARAMS:
        raise ValueError("Too many parameters")

    params[: len(values)] = values
    mask[: len(values)] = True
    return params, mask


def make_unique_root_sample(
    terms: List[Tuple[int, float, float, float]],
    root: float,
    params: List[float],
    valid_domain: Tuple[float, float] = (-np.inf, np.inf),
) -> Sample:
    bias = -sum(
        coefficient * atom_value(atom, p1, p2, root)
        for atom, coefficient, p1, p2 in terms
    )
    param_array, param_mask = parameter_arrays(params)

    return Sample(
        bias=float(bias),
        terms=terms,
        roots=np.asarray([root], dtype=np.float64),
        params=param_array,
        param_mask=param_mask,
        valid_lo=float(valid_domain[0]),
        valid_hi=float(valid_domain[1]),
    )


def real_roots_polynomial(
    descending_coefficients: List[float],
    valid_lo: float = -np.inf,
    valid_hi: float = np.inf,
) -> np.ndarray:
    roots = np.roots(np.asarray(descending_coefficients, dtype=np.float64))
    roots = roots.real[np.abs(roots.imag) < 1e-9]
    roots = np.sort(roots)
    roots = roots[
        (roots >= valid_lo)
        & (roots <= valid_hi)
        & np.isfinite(roots)
    ]
    return roots.astype(np.float64)


# ============================================================
# Template sampler
# ============================================================

def make_sample(
    template_id: int,
    rng: np.random.Generator,
) -> Sample:
    root = float(rng.uniform(0.04, 0.46))
    root *= float(rng.choice([-1.0, 1.0]))

    positive_root_templates = {
        0, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 20, 25
    }
    if template_id in positive_root_templates:
        root = abs(root)

    if template_id == 0:
        amplitude = rng.uniform(0.5, 2.0)
        decay = rng.uniform(0.2, 2.0)
        threshold = amplitude * math.exp(-decay * root)
        return make_unique_root_sample(
            [(ATOM_EXP, amplitude, -decay, 0.0)],
            root,
            [amplitude, decay, threshold, root],
            (0.0, np.inf),
        )

    if template_id == 1:
        mgl = rng.uniform(0.1, 1.0)
        stiffness = rng.uniform(1.2 * mgl, 3.0)
        torque = stiffness * root + mgl * math.sin(root)
        return make_unique_root_sample(
            [
                (ATOM_POLY, stiffness, 1.0, 0.0),
                (ATOM_SIN, mgl, 1.0, 0.0),
            ],
            root,
            [stiffness, mgl, torque, root],
        )

    if template_id == 2:
        eccentricity = rng.uniform(0.0, 0.85)
        mean_anomaly = root - eccentricity * math.sin(root)
        return make_unique_root_sample(
            [
                (ATOM_POLY, 1.0, 1.0, 0.0),
                (ATOM_SIN, -eccentricity, 1.0, 0.0),
            ],
            root,
            [eccentricity, mean_anomaly, root],
        )

    if template_id == 3:
        beta = rng.uniform(0.0, 0.85)
        current = root + beta * math.sin(root)
        return make_unique_root_sample(
            [
                (ATOM_POLY, 1.0, 1.0, 0.0),
                (ATOM_SIN, beta, 1.0, 0.0),
            ],
            root,
            [beta, current, root],
        )

    if template_id == 4:
        beta = rng.uniform(0.05, 0.5)
        omega = rng.uniform(0.5, 3.0)
        alpha = rng.uniform(1.2 * beta * omega, 3.0)
        phase = rng.uniform(-math.pi, math.pi)
        voltage = (
            alpha * root
            + beta * math.sin(omega * root + phase)
        )
        return make_unique_root_sample(
            [
                (ATOM_POLY, alpha, 1.0, 0.0),
                (ATOM_SIN, beta, omega, phase),
            ],
            root,
            [alpha, beta, omega, phase, voltage, root],
        )

    if template_id == 5:
        beta = rng.uniform(0.05, 0.5)
        omega = rng.uniform(0.5, 3.0)
        alpha = rng.uniform(1.2 * beta * omega, 3.0)
        phase = rng.uniform(-math.pi, math.pi)
        observation = (
            alpha * root
            + beta * math.cos(omega * root + phase)
        )
        return make_unique_root_sample(
            [
                (ATOM_POLY, alpha, 1.0, 0.0),
                (ATOM_COS, beta, omega, phase),
            ],
            root,
            [alpha, beta, omega, phase, observation, root],
        )

    if template_id in {6, 7}:
        conductance = rng.uniform(0.5, 2.0)
        saturation_current = rng.uniform(0.01, 0.2)
        thermal_voltage = rng.uniform(0.2, 0.8)
        current = (
            conductance * root
            + saturation_current * math.exp(root / thermal_voltage)
        )
        return make_unique_root_sample(
            [
                (ATOM_POLY, conductance, 1.0, 0.0),
                (
                    ATOM_EXP,
                    saturation_current,
                    1.0 / thermal_voltage,
                    0.0,
                ),
            ],
            root,
            [
                conductance,
                saturation_current,
                thermal_voltage,
                current,
                root,
            ],
        )

    if template_id == 8:
        prefactor = rng.uniform(0.5, 2.0)
        gamma = rng.uniform(0.2, 2.0)
        target_rate = prefactor * math.exp(-gamma * root)
        return make_unique_root_sample(
            [(ATOM_EXP, prefactor, -gamma, 0.0)],
            root,
            [prefactor, gamma, target_rate, root],
            (0.0, np.inf),
        )

    if template_id == 9:
        incident = rng.uniform(0.5, 2.0)
        attenuation = rng.uniform(0.2, 2.0)

        # derivative:
        # -attenuation * incident * exp(-attenuation*z) + leakage
        #
        # z >= 0에서 단조 증가를 보장하기 위해 leakage를
        # attenuation * incident보다 충분히 크게 설정한다.
        leakage_min = 1.1 * attenuation * incident

        # leakage_min이 4.0보다 커져도 high > low가 되도록 한다.
        leakage_max = max(
            4.0,
            leakage_min + 0.5,
            1.5 * leakage_min,
        )

        leakage = rng.uniform(
            leakage_min,
            leakage_max,
        )

        observed = (
            incident * math.exp(-attenuation * root)
            + leakage * root
        )

        return make_unique_root_sample(
            [
                (
                    ATOM_EXP,
                    incident,
                    -attenuation,
                    0.0,
                ),
                (
                    ATOM_POLY,
                    leakage,
                    1.0,
                    0.0,
                ),
            ],
            root,
            [
                incident,
                attenuation,
                leakage,
                observed,
                root,
            ],
            (0.0, np.inf),
        )

    if template_id == 10:
        epsilon_sigma = rng.uniform(0.05, 0.8)
        convection = rng.uniform(0.3, 2.0)
        heat = epsilon_sigma * root**4 + convection * root
        return make_unique_root_sample(
            [
                (ATOM_POLY, epsilon_sigma, 4.0, 0.0),
                (ATOM_POLY, convection, 1.0, 0.0),
            ],
            root,
            [epsilon_sigma, convection, heat, root],
            (0.0, np.inf),
        )

    if template_id == 11:
        conductivity = rng.uniform(0.3, 2.0)
        radiation = rng.uniform(0.05, 0.8)
        heat = conductivity * root + radiation * root**4
        return make_unique_root_sample(
            [
                (ATOM_POLY, conductivity, 1.0, 0.0),
                (ATOM_POLY, radiation, 4.0, 0.0),
            ],
            root,
            [conductivity, radiation, heat, root],
            (0.0, np.inf),
        )

    if template_id == 12:
        pressure = rng.uniform(0.5, 3.0)
        nrt = pressure * root
        return make_unique_root_sample(
            [(ATOM_POLY, pressure, 1.0, 0.0)],
            root,
            [pressure, nrt, root],
            (0.0, np.inf),
        )

    if template_id == 13:
        roots = np.empty(0, dtype=np.float64)

        for _ in range(100):
            pressure = rng.uniform(0.1, 2.0)
            temperature = rng.uniform(0.7, 1.3)
            coefficients = [
                3.0 * pressure,
                -(pressure + 8.0 * temperature),
                9.0,
                -3.0,
            ]
            roots = real_roots_polynomial(
                coefficients,
                valid_lo=(1.0 / 3.0) + 1e-6,
                valid_hi=np.inf,
            )
            if roots.size:
                break

        if not roots.size:
            raise RuntimeError("Failed to sample van der Waals roots")

        params, mask = parameter_arrays([pressure, temperature])

        return Sample(
            bias=-3.0,
            terms=[
                (ATOM_POLY, 3.0 * pressure, 3.0, 0.0),
                (
                    ATOM_POLY,
                    -(pressure + 8.0 * temperature),
                    2.0,
                    0.0,
                ),
                (ATOM_POLY, 9.0, 1.0, 0.0),
            ],
            roots=roots[:MAX_ROOTS],
            params=params,
            param_mask=mask,
            valid_lo=(1.0 / 3.0) + 1e-6,
            valid_hi=np.inf,
        )

    if template_id == 14:
        coefficient_a = rng.uniform(3.0, 6.0)
        coefficient_b = rng.uniform(0.5, 3.0)
        coefficient_c = rng.uniform(0.8, 3.0)

        log_pressure = (
            coefficient_a
            - coefficient_b / (coefficient_c + root)
        )

        # -B/(C+z) = -(B/C)/(1+z/C)
        terms = [
            (
                ATOM_INV_LINEAR,
                -coefficient_b / coefficient_c,
                1.0 / coefficient_c,
                0.0,
            )
        ]

        return make_unique_root_sample(
            terms,
            root,
            [
                coefficient_a,
                coefficient_b,
                coefficient_c,
                log_pressure,
                root,
            ],
            (-coefficient_c + 1e-6, np.inf),
        )

    if template_id == 15:
        vmax = rng.uniform(0.5, 2.0)
        michaelis = rng.uniform(0.2, 2.0)
        velocity = vmax * root / (michaelis + root)

        # V*z/(K+z)-v = V-v - V/(1+z/K)
        params, mask = parameter_arrays(
            [vmax, michaelis, velocity, root]
        )

        return Sample(
            bias=float(vmax - velocity),
            terms=[
                (
                    ATOM_INV_LINEAR,
                    -vmax,
                    1.0 / michaelis,
                    0.0,
                )
            ],
            roots=np.asarray([root], dtype=np.float64),
            params=params,
            param_mask=mask,
            valid_lo=0.0,
            valid_hi=np.inf,
        )

    if template_id == 16:
        adsorption_constant = rng.uniform(0.2, 2.0)
        theta = (
            adsorption_constant * root
            / (1.0 + adsorption_constant * root)
        )

        # theta - Kz/(1+Kz) = theta-1 + 1/(1+Kz)
        params, mask = parameter_arrays(
            [theta, adsorption_constant, root]
        )

        return Sample(
            bias=float(theta - 1.0),
            terms=[
                (
                    ATOM_INV_LINEAR,
                    1.0,
                    adsorption_constant,
                    0.0,
                )
            ],
            roots=np.asarray([root], dtype=np.float64),
            params=params,
            param_mask=mask,
            valid_lo=0.0,
            valid_hi=np.inf,
        )

    if template_id == 17:
        hill_constant = rng.uniform(0.2, 2.0)
        theta = root**2 / (hill_constant**2 + root**2)

        # theta-z²/(K²+z²) = theta-1 + 1/(1+z²/K²)
        params, mask = parameter_arrays(
            [theta, hill_constant, root]
        )

        return Sample(
            bias=float(theta - 1.0),
            terms=[
                (
                    ATOM_INV_QUAD,
                    1.0,
                    1.0 / (hill_constant**2),
                    0.0,
                )
            ],
            roots=np.asarray([root], dtype=np.float64),
            params=params,
            param_mask=mask,
            valid_lo=0.0,
            valid_hi=np.inf,
        )

    if template_id == 18:
        max_growth = rng.uniform(0.5, 2.0)
        half_saturation = rng.uniform(0.2, 2.0)
        dilution = (
            max_growth * root
            / (half_saturation + root)
        )

        params, mask = parameter_arrays(
            [max_growth, half_saturation, dilution, root]
        )

        return Sample(
            bias=float(max_growth - dilution),
            terms=[
                (
                    ATOM_INV_LINEAR,
                    -max_growth,
                    1.0 / half_saturation,
                    0.0,
                )
            ],
            roots=np.asarray([root], dtype=np.float64),
            params=params,
            param_mask=mask,
            valid_lo=0.0,
            valid_hi=np.inf,
        )

    if template_id == 19:
        alpha = rng.uniform(0.1, 0.8)
        beta = rng.uniform(0.2, 2.0)
        resistance = rng.uniform(0.2, 2.0)
        standard_potential = rng.uniform(-1.0, 1.0)

        measured_voltage = (
            standard_potential
            - alpha * math.log1p(beta * root)
            - resistance * root
        )

        return make_unique_root_sample(
            [
                (ATOM_LOG1P, -alpha, beta, 0.0),
                (ATOM_POLY, -resistance, 1.0, 0.0),
            ],
            root,
            [
                standard_potential,
                alpha,
                beta,
                resistance,
                measured_voltage,
                root,
            ],
            (-1.0 / beta + 1e-6, np.inf),
        )

    if template_id == 20:
        coefficient_c = 2.0 / math.log(10.0)
        coefficient_a = rng.uniform(0.02, 0.2)
        coefficient_b = rng.uniform(0.01, 0.2)

        target = (
            root
            + coefficient_c
            * math.log(coefficient_a + coefficient_b * root)
        )

        # ln(A+Bz)=ln(A)+ln(1+(B/A)z)
        terms = [
            (ATOM_POLY, 1.0, 1.0, 0.0),
            (
                ATOM_LOG1P,
                coefficient_c,
                coefficient_b / coefficient_a,
                0.0,
            ),
        ]

        params, mask = parameter_arrays(
            [
                coefficient_c,
                coefficient_a,
                coefficient_b,
                target,
                root,
            ]
        )

        return Sample(
            bias=float(
                coefficient_c * math.log(coefficient_a)
                - target
            ),
            terms=terms,
            roots=np.asarray([root], dtype=np.float64),
            params=params,
            param_mask=mask,
            valid_lo=max(
                0.0,
                -coefficient_a / coefficient_b + 1e-6,
            ),
            valid_hi=np.inf,
        )

    if template_id == 21:
        alpha = rng.uniform(0.3, 2.0)
        absolute_root = abs(root)
        c_value = math.cosh(alpha * absolute_root)
        roots = np.asarray(
            [-absolute_root, absolute_root],
            dtype=np.float64,
        )
        params, mask = parameter_arrays(
            [alpha, c_value, absolute_root]
        )

        return Sample(
            bias=float(-c_value),
            terms=[
                (ATOM_COSH, 1.0, alpha, 0.0)
            ],
            roots=roots,
            params=params,
            param_mask=mask,
            valid_lo=-np.inf,
            valid_hi=np.inf,
        )

    if template_id == 22:
        alpha = rng.uniform(0.3, 2.0)
        heat_flux = math.sinh(alpha * root)
        return make_unique_root_sample(
            [(ATOM_SINH, 1.0, alpha, 0.0)],
            root,
            [alpha, heat_flux, root],
        )

    if template_id == 23:
        alpha = rng.uniform(0.3, 2.0)
        beta = rng.uniform(0.05, 0.5)
        gamma = rng.uniform(0.3, 2.0)
        field = (
            alpha * root
            + beta * math.sinh(gamma * root)
        )
        return make_unique_root_sample(
            [
                (ATOM_POLY, alpha, 1.0, 0.0),
                (ATOM_SINH, beta, gamma, 0.0),
            ],
            root,
            [alpha, beta, gamma, field, root],
        )

    if template_id == 24:
        alpha = rng.uniform(0.3, 2.0)
        beta = rng.uniform(0.05, 0.8)
        gamma = rng.uniform(0.3, 3.0)
        observation = (
            alpha * root
            + beta * math.atan(gamma * root)
        )
        return make_unique_root_sample(
            [
                (ATOM_POLY, alpha, 1.0, 0.0),
                (ATOM_ATAN, beta, gamma, 0.0),
            ],
            root,
            [alpha, beta, gamma, observation, root],
        )

    if template_id == 25:
        gamma = rng.uniform(0.2, 1.5)
        alpha = rng.uniform(0.3, 2.0)
        beta = rng.uniform(0.05, 0.8)

        observation = (
            alpha * root
            + beta * math.sqrt(1.0 + gamma * root)
        )

        return make_unique_root_sample(
            [
                (ATOM_POLY, alpha, 1.0, 0.0),
                (ATOM_SQRT1P, beta, gamma, 0.0),
            ],
            root,
            [alpha, beta, gamma, observation, root],
            (-1.0 / gamma + 1e-6, np.inf),
        )

    if template_id == 26:
        alpha = rng.uniform(0.3, 3.0)
        absolute_root = abs(root)
        height = 1.0 / (
            1.0 + alpha * absolute_root**2
        )
        roots = np.asarray(
            [-absolute_root, absolute_root],
            dtype=np.float64,
        )
        params, mask = parameter_arrays(
            [alpha, height, absolute_root]
        )

        return Sample(
            bias=float(-height),
            terms=[
                (ATOM_INV_QUAD, 1.0, alpha, 0.0)
            ],
            roots=roots,
            params=params,
            param_mask=mask,
            valid_lo=-np.inf,
            valid_hi=np.inf,
        )

    if template_id == 27:
        mu = rng.uniform(0.03, 0.25)
        force = root**3 - mu * root

        roots = real_roots_polynomial(
            [1.0, 0.0, -mu, -force],
            valid_lo=-np.inf,
            valid_hi=np.inf,
        )
        params, mask = parameter_arrays(
            [mu, force, root]
        )

        return Sample(
            bias=float(-force),
            terms=[
                (ATOM_POLY, 1.0, 3.0, 0.0),
                (ATOM_POLY, -mu, 1.0, 0.0),
            ],
            roots=roots[:MAX_ROOTS],
            params=params,
            param_mask=mask,
            valid_lo=-np.inf,
            valid_hi=np.inf,
        )

    raise ValueError(f"Unknown template ID: {template_id}")


# ============================================================
# Global coordinate transform
# ============================================================

def interval_center(values: np.ndarray) -> np.ndarray:
    return np.floor(
        np.asarray(values, dtype=np.float64) + 0.5
    ).astype(np.int64)


def split_for_shard(index: int, total_shards: int) -> str:
    if total_shards == 20:
        if index < 16:
            return "train"
        if index < 18:
            return "val"
        return "test"

    train_end = int(0.8 * total_shards)
    val_end = int(0.9 * total_shards)

    if index < train_end:
        return "train"
    if index < val_end:
        return "val"
    return "test"


def sample_target_x(
    rng: np.random.Generator,
    bucket: int,
    max_abs_root: float,
) -> float:
    if max_abs_root <= 1.0:
        return float(
            rng.uniform(
                -0.9 * max_abs_root,
                0.9 * max_abs_root,
            )
        )

    if bucket == 0:
        limit = min(8.0, 0.9 * max_abs_root)
        return float(rng.uniform(-limit, limit))

    bucket_ranges = [
        (8.0, min(1e3, 0.9 * max_abs_root)),
        (1e3, min(1e5, 0.9 * max_abs_root)),
        (1e5, 0.9 * max_abs_root),
    ]

    lower, upper = bucket_ranges[bucket - 1]

    if upper <= lower:
        upper = max(1.0, 0.9 * max_abs_root)
        lower = max(1e-3, upper / 10.0)

    magnitude = math.exp(
        rng.uniform(
            math.log(lower),
            math.log(upper),
        )
    )
    return float(rng.choice([-1.0, 1.0]) * magnitude)


def transform_domain(
    valid_lo: float,
    valid_hi: float,
    affine_a: float,
    affine_b: float,
) -> Tuple[float, float]:
    transformed = []

    for endpoint in (valid_lo, valid_hi):
        if np.isfinite(endpoint):
            transformed.append(
                (endpoint - affine_b) / affine_a
            )
        else:
            sign = np.sign(endpoint) / np.sign(affine_a)
            transformed.append(sign * np.inf)

    return (
        float(min(transformed)),
        float(max(transformed)),
    )


def sample_affine_transform(
    roots: np.ndarray,
    rng: np.random.Generator,
    bucket: int,
    max_abs_root: float,
    independent_b_max: float,
) -> Tuple[float, float, np.ndarray]:
    """Sample a and b without using any root or target coordinate.

    Rejection only enforces the declared evaluation support.  Crucially, b is
    never computed from a root, so -b/a is not a planted root locator.
    ``bucket`` is retained in the signature for generator compatibility but is
    intentionally not used by the affine sampler.
    """
    del bucket
    for _ in range(10_000):
        affine_a = float(
            rng.choice([-1.0, 1.0])
            * math.exp(
                rng.uniform(
                    math.log(0.5),
                    math.log(2.5),
                )
            )
        )
        affine_b = float(rng.uniform(-independent_b_max, independent_b_max))
        global_roots = (
            roots - affine_b
        ) / affine_a

        if (
            np.all(np.isfinite(global_roots))
            and np.max(np.abs(global_roots))
            <= max_abs_root
        ):
            return affine_a, affine_b, global_roots

    raise RuntimeError(
        "Could not independently sample affine coefficients with all roots inside MAX_ABS_ROOT"
    )


# ============================================================
# Shard generation
# ============================================================

def generate_shard(job: Tuple) -> Dict:
    (
        shard_index,
        split,
        sample_count,
        output_path_text,
        seed,
        max_abs_root,
        compressed,
        overwrite,
        independent_b_max,
    ) = job

    output_path = Path(output_path_text)

    if output_path.exists() and not overwrite:
        return {
            "file": str(output_path),
            "skipped": True,
        }

    rng = np.random.default_rng(seed)
    term_shape = (sample_count, MAX_TERMS)

    bias = np.zeros(sample_count, dtype=np.float64)
    n_terms = np.zeros(sample_count, dtype=np.uint8)

    atom_type = np.full(
        term_shape,
        255,
        dtype=np.uint8,
    )
    atom_coef = np.zeros(term_shape, dtype=np.float64)
    atom_p1 = np.zeros(term_shape, dtype=np.float64)
    atom_p2 = np.zeros(term_shape, dtype=np.float64)

    roots_all = np.full(
        (sample_count, MAX_ROOTS),
        np.nan,
        dtype=np.float64,
    )
    root_count = np.zeros(sample_count, dtype=np.uint8)

    target_centers = np.zeros(
        (sample_count, MAX_TARGETS),
        dtype=np.int64,
    )
    target_mask = np.zeros(
        (sample_count, MAX_TARGETS),
        dtype=bool,
    )
    target_count = np.zeros(sample_count, dtype=np.uint8)

    root_nearest = np.zeros(sample_count, dtype=np.float64)
    nearest_center = np.zeros(sample_count, dtype=np.int64)
    center_z = np.zeros(sample_count, dtype=np.float64)

    affine_a = np.zeros(sample_count, dtype=np.float64)
    affine_b = np.zeros(sample_count, dtype=np.float64)

    valid_x_lo = np.zeros(sample_count, dtype=np.float64)
    valid_x_hi = np.zeros(sample_count, dtype=np.float64)

    template_id = np.zeros(sample_count, dtype=np.uint8)
    magnitude_bucket = np.zeros(sample_count, dtype=np.uint8)

    params = np.zeros(
        (sample_count, MAX_PARAMS),
        dtype=np.float64,
    )
    param_mask = np.zeros(
        (sample_count, MAX_PARAMS),
        dtype=bool,
    )

    symbolic_expr = np.empty(
        sample_count,
        dtype="S160",
    )
    equation_id = np.zeros(
        sample_count,
        dtype=np.uint64,
    )

    for row in range(sample_count):
        selected_template = int(
            rng.integers(0, len(TEMPLATES))
        )
        sample = make_sample(
            selected_template,
            rng,
        )

        # Placeholder retained only for the compatible sampler signature.
        # The reported magnitude stratum is assigned from the realized root.
        bucket = 0

        (
            current_a,
            current_b,
            global_roots,
        ) = sample_affine_transform(
            sample.roots,
            rng,
            bucket,
            max_abs_root,
            independent_b_max,
        )

        # nearest-to-zero root를 먼저 배치한다.
        order = np.argsort(np.abs(global_roots))
        global_roots = global_roots[order][:MAX_ROOTS]

        unique_centers: List[int] = []

        for center in interval_center(global_roots):
            integer_center = int(center)
            if integer_center not in unique_centers:
                unique_centers.append(integer_center)

        unique_centers = unique_centers[:MAX_TARGETS]

        bias[row] = sample.bias
        n_terms[row] = len(sample.terms)

        affine_a[row] = current_a
        affine_b[row] = current_b

        roots_all[row, : len(global_roots)] = global_roots
        root_count[row] = len(global_roots)

        nearest_index = int(
            np.argmin(np.abs(global_roots))
        )
        root_nearest[row] = global_roots[nearest_index]
        bucket = int(np.searchsorted([8.0, 16.0, 32.0], abs(root_nearest[row]), side="right"))

        nearest_center[row] = int(
            interval_center(
                np.asarray([root_nearest[row]])
            )[0]
        )
        center_z[row] = np.arcsinh(
            nearest_center[row] / CENTER_SCALE
        )

        target_centers[
            row,
            : len(unique_centers),
        ] = unique_centers
        target_mask[
            row,
            : len(unique_centers),
        ] = True
        target_count[row] = len(unique_centers)

        valid_x_lo[row], valid_x_hi[row] = (
            transform_domain(
                sample.valid_lo,
                sample.valid_hi,
                current_a,
                current_b,
            )
        )

        template_id[row] = selected_template
        magnitude_bucket[row] = bucket

        params[row] = sample.params
        param_mask[row] = sample.param_mask

        symbolic_expr[row] = (
            TEMPLATES[selected_template][2].encode("utf-8")
        )

        for term_index, (
            current_atom,
            coefficient,
            parameter_1,
            parameter_2,
        ) in enumerate(sample.terms):
            atom_type[row, term_index] = current_atom
            atom_coef[row, term_index] = coefficient
            atom_p1[row, term_index] = parameter_1
            atom_p2[row, term_index] = parameter_2

        equation_id[row] = np.uint64(
            (shard_index << 48) + row
        )

    payload = {
        "bias": bias,
        "n_terms": n_terms,
        "atom_type": atom_type,
        "atom_coef": atom_coef,
        "atom_p1": atom_p1,
        "atom_p2": atom_p2,

        "affine_a": affine_a,
        "affine_b": affine_b,

        "global_roots_all": roots_all,
        "global_root_count": root_count,

        # 기존 local/refinement 코드 호환 alias
        "roots_all": roots_all,
        "root_count": root_count,
        "nearest_global_root": root_nearest,
        "root_nearest": root_nearest,

        "target_centers": target_centers,
        "target_mask": target_mask,
        "target_count": target_count,
        "nearest_center": nearest_center,
        "center_z": center_z,

        "valid_x_lo": valid_x_lo,
        "valid_x_hi": valid_x_hi,

        "template_id": template_id,
        "magnitude_bucket": magnitude_bucket,
        "params": params,
        "param_mask": param_mask,
        "symbolic_expr": symbolic_expr,
        "equation_id": equation_id,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(".tmp.npz")

    if compressed:
        np.savez_compressed(
            temporary_path,
            **payload,
        )
    else:
        np.savez(
            temporary_path,
            **payload,
        )

    os.replace(
        temporary_path,
        output_path,
    )

    return {
        "file": str(output_path),
        "n": sample_count,
        "split": split,
        "bucket_counts": {
            str(bucket_id): int(
                (magnitude_bucket == bucket_id).sum()
            )
            for bucket_id in range(4)
        },
        "mean_roots": float(root_count.mean()),
        "max_abs_root": float(
            np.nanmax(np.abs(roots_all))
        ),
    }


# ============================================================
# Validation
# ============================================================

def validate_outputs(
    output_dir: Path,
    expected_shards: int,
    expected_per_shard: int,
    max_abs_root: float,
) -> Dict:
    shard_files = sorted(
        output_dir.glob("*_shard_*.npz")
    )

    if len(shard_files) != expected_shards:
        raise RuntimeError(
            f"Expected {expected_shards} shards, "
            f"found {len(shard_files)}"
        )

    total_rows = 0
    split_rows = {
        "train": 0,
        "val": 0,
        "test": 0,
    }
    all_ids = []

    for shard_path in shard_files:
        with np.load(
            shard_path,
            allow_pickle=False,
        ) as data:
            row_count = len(data["bias"])

            if row_count != expected_per_shard:
                raise RuntimeError(
                    f"{shard_path.name}: "
                    f"{row_count} != {expected_per_shard}"
                )

            total_rows += row_count

            split_name = shard_path.name.split(
                "_shard_"
            )[0]
            split_rows[split_name] = (
                split_rows.get(split_name, 0)
                + row_count
            )

            roots = np.asarray(
                data["roots_all"],
                dtype=np.float64,
            )
            counts = np.asarray(
                data["root_count"],
                dtype=np.int64,
            )
            centers = np.asarray(
                data["target_centers"],
                dtype=np.int64,
            )
            masks = np.asarray(
                data["target_mask"],
                dtype=bool,
            )

            valid_root_mask = (
                np.arange(roots.shape[1])[None, :]
                < counts[:, None]
            )

            if not np.all(
                np.isfinite(
                    roots[valid_root_mask]
                )
            ):
                raise RuntimeError(
                    f"{shard_path.name}: non-finite roots"
                )

            if (
                np.max(
                    np.abs(
                        roots[valid_root_mask]
                    )
                )
                > max_abs_root + 1e-6
            ):
                raise RuntimeError(
                    f"{shard_path.name}: "
                    "root exceeds MAX_ABS_ROOT"
                )

            calculated_centers = interval_center(
                roots
            )

            for row in range(row_count):
                actual = set(
                    calculated_centers[
                        row,
                        : counts[row],
                    ].tolist()
                )
                labelled = set(
                    centers[row][masks[row]].tolist()
                )

                if actual != labelled:
                    raise RuntimeError(
                        f"{shard_path.name}, row={row}: "
                        f"center mismatch: {actual} != {labelled}"
                    )

            all_ids.append(
                np.asarray(
                    data["equation_id"],
                    dtype=np.uint64,
                )
            )

    concatenated_ids = np.concatenate(all_ids)

    if len(np.unique(concatenated_ids)) != len(
        concatenated_ids
    ):
        raise RuntimeError(
            "Duplicate equation_id detected"
        )

    report = {
        "files": len(shard_files),
        "rows": total_rows,
        "split_rows": split_rows,
        "unique_equation_ids": int(
            len(np.unique(concatenated_ids))
        ),
    }

    (
        output_dir / "validation_report.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return report


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    environment = os.environ.get

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source-dir",
        default=environment("SOURCE_DIR", ""),
    )
    parser.add_argument(
        "--out-dir",
        default=environment(
            "OUT_DIR",
            "./realworld_equation_data",
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(environment("WORKERS", "20")),
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=int(environment("NUM_SHARDS", "20")),
    )
    parser.add_argument(
        "--per-shard",
        type=int,
        default=int(environment("PER_SHARD", "50000")),
    )
    parser.add_argument(
        "--max-abs-root",
        type=float,
        default=float(
            environment(
                "MAX_ABS_ROOT",
                "1000000",
            )
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(environment("SEED", "20260802")),
    )
    parser.add_argument(
        "--compressed",
        action="store_true",
        default=environment("COMPRESSED", "0") == "1",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=environment("OVERWRITE", "0") == "1",
    )
    parser.add_argument(
        "--independent-b-max",
        type=float,
        default=float(environment("INDEPENDENT_B_MAX", "24")),
        help="Sample b ~ Uniform[-B,B], independently of roots and a.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.num_shards <= 0:
        raise ValueError("NUM_SHARDS must be positive")
    if args.per_shard <= 0:
        raise ValueError("PER_SHARD must be positive")
    if args.workers <= 0:
        raise ValueError("WORKERS must be positive")
    if args.max_abs_root <= 0:
        raise ValueError("MAX_ABS_ROOT must be positive")
    if not np.isfinite(args.independent_b_max) or args.independent_b_max <= 0:
        raise ValueError("INDEPENDENT_B_MAX must be positive and finite")

    output_dir = Path(
        args.out_dir
    ).expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    jobs = []

    for shard_index in range(args.num_shards):
        split = split_for_shard(
            shard_index,
            args.num_shards,
        )

        shard_path = output_dir / (
            f"{split}_shard_"
            f"{shard_index:02d}_"
            f"{args.per_shard:06d}.npz"
        )

        jobs.append(
            (
                shard_index,
                split,
                args.per_shard,
                str(shard_path),
                args.seed + 1_000_003 * shard_index,
                args.max_abs_root,
                args.compressed,
                args.overwrite,
                args.independent_b_max,
            )
        )

    print("=" * 80)
    print("REAL-WORLD EQUATION DATASET GENERATOR")
    print("SOURCE_DIR   =", args.source_dir)
    print("OUT_DIR      =", output_dir)
    print("WORKERS      =", args.workers)
    print("NUM_SHARDS   =", args.num_shards)
    print("PER_SHARD    =", args.per_shard)
    print(
        "TOTAL        =",
        args.num_shards * args.per_shard,
    )
    print("MAX_ABS_ROOT =", args.max_abs_root)
    print("AFFINE DESIGN= root-independent")
    print("B ~ U(-B,B)  =", args.independent_b_max)
    print("COMPRESSED   =", args.compressed)
    print("=" * 80)

    started = time.time()
    shard_results = []

    with cf.ProcessPoolExecutor(
        max_workers=min(
            args.workers,
            args.num_shards,
        )
    ) as executor:
        for result in executor.map(
            generate_shard,
            jobs,
        ):
            shard_results.append(result)
            print(
                "[OK]",
                result,
                flush=True,
            )

    validation = validate_outputs(
        output_dir=output_dir,
        expected_shards=args.num_shards,
        expected_per_shard=args.per_shard,
        max_abs_root=args.max_abs_root,
    )

    manifest = {
        "schema": "realworld_global_interval_v1",
        "created_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "source_dir": args.source_dir,
        "num_shards": args.num_shards,
        "per_shard": args.per_shard,
        "total_rows": (
            args.num_shards
            * args.per_shard
        ),
        "max_abs_root": args.max_abs_root,
        "center_scale": CENTER_SCALE,
        "affine_design": "root_independent_rejection_conditioned_on_root_support",
        "affine_a_distribution": "sign * log_uniform(0.5, 2.5)",
        "affine_b_distribution": f"uniform(-{args.independent_b_max}, {args.independent_b_max})",
        "independent_b_max": args.independent_b_max,
        "magnitude_bucket_definition": "abs(nearest global root): [0,8), [8,16), [16,32), [32,48]",
        "atom_names": ATOM_NAMES,
        "templates": [
            {
                "id": template_index,
                "key": template[0],
                "name_ko": template[1],
                "symbolic": template[2],
                "param_names": template[3],
            }
            for template_index, template
            in enumerate(TEMPLATES)
        ],
        "shards": shard_results,
        "validation": validation,
    }

    (
        output_dir / "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 80)
    print("VALIDATION PASSED")
    print(
        json.dumps(
            validation,
            ensure_ascii=False,
            indent=2,
        )
    )
    print("Elapsed seconds:", time.time() - started)
    print("Output:", output_dir)
    print("=" * 80)


if __name__ == "__main__":
    main()
