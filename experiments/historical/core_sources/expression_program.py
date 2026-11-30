#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Expression-tree grammar for local single-variable equations.

The generator deliberately supports:
- additive primitive terms,
- products between functions,
- depth-2 nonlinear compositions,
- mixed expressions,
- the main IEEE legacy equation structures.

Equations are sampled first. A sample is accepted only after the exact equation
is verified to have a real root in the local domain. No root is inserted into
or used to set the equation constant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


# Prefix-program op IDs. Keep < 256 so program_op can be uint8.
OP_PAD = 0
OP_CONST = 1
OP_VAR = 2
OP_ADD = 3
OP_MUL = 4
OP_NEG = 5
OP_SIN = 6
OP_COS = 7
OP_TANH = 8
OP_EXP = 9
OP_SOFTPLUS = 10
OP_RATIONAL = 11          # 1 / (1 + z^2)
OP_SQUARE = 12
OP_CUBE = 13
OP_LOG1P_SQ = 14         # log(1 + z^2)
OP_SQRT1P_SQ = 15        # sqrt(1 + z^2)
OP_SINH = 16
OP_COSH = 17
OP_ATAN = 18
OP_RECIP = 19             # 1 / z
OP_LOG1P = 20             # log(1 + z)
OP_SQRT = 21

OP_NAMES: Dict[int, str] = {
    OP_PAD: "pad",
    OP_CONST: "const",
    OP_VAR: "x",
    OP_ADD: "add",
    OP_MUL: "mul",
    OP_NEG: "neg",
    OP_SIN: "sin",
    OP_COS: "cos",
    OP_TANH: "tanh",
    OP_EXP: "exp",
    OP_SOFTPLUS: "softplus",
    OP_RATIONAL: "rational",
    OP_SQUARE: "square",
    OP_CUBE: "cube",
    OP_LOG1P_SQ: "log1p_sq",
    OP_SQRT1P_SQ: "sqrt1p_sq",
    OP_SINH: "sinh",
    OP_COSH: "cosh",
    OP_ATAN: "atan",
    OP_RECIP: "recip",
    OP_LOG1P: "log1p",
    OP_SQRT: "sqrt",
}

OP_ARITY: Dict[int, int] = {
    OP_PAD: 0,
    OP_CONST: 0,
    OP_VAR: 0,
    OP_ADD: 2,
    OP_MUL: 2,
    OP_NEG: 1,
    OP_SIN: 1,
    OP_COS: 1,
    OP_TANH: 1,
    OP_EXP: 1,
    OP_SOFTPLUS: 1,
    OP_RATIONAL: 1,
    OP_SQUARE: 1,
    OP_CUBE: 1,
    OP_LOG1P_SQ: 1,
    OP_SQRT1P_SQ: 1,
    OP_SINH: 1,
    OP_COSH: 1,
    OP_ATAN: 1,
    OP_RECIP: 1,
    OP_LOG1P: 1,
    OP_SQRT: 1,
}

NUM_OPS = max(OP_NAMES) + 1
MAX_PROGRAM_NODES = 96

GROUP_ADDITIVE = 0
GROUP_PRODUCT = 1
GROUP_COMPOSITION = 2
GROUP_MIXED = 3
GROUP_IEEE = 4

GROUP_NAMES = {
    GROUP_ADDITIVE: "additive",
    GROUP_PRODUCT: "product",
    GROUP_COMPOSITION: "composition",
    GROUP_MIXED: "mixed",
    GROUP_IEEE: "ieee_legacy",
}

IEEE_FAMILY_NAMES = [
    "damped_cosine",
    "damped_cosine_plus_cosine",
    "asymmetric_polynomial",
    "linear_plus_tanh",
    "damped_sine",
    "exp_times_cosh",
    "tanh_response",
    "activation_log",
    "arrhenius_reciprocal",
    "diode_exponential",
    "michaelis_menten",
]


@dataclass(frozen=True)
class Node:
    op: int
    value: float = 0.0
    children: Tuple["Node", ...] = ()


def const(value: float) -> Node:
    return Node(OP_CONST, float(value), ())


def var() -> Node:
    return Node(OP_VAR, 0.0, ())


def unary(op: int, child: Node) -> Node:
    if OP_ARITY[op] != 1:
        raise ValueError(f"op {op} is not unary")
    return Node(op, 0.0, (child,))


def binary(op: int, left: Node, right: Node) -> Node:
    if OP_ARITY[op] != 2:
        raise ValueError(f"op {op} is not binary")
    return Node(op, 0.0, (left, right))


def add(left: Node, right: Node) -> Node:
    return binary(OP_ADD, left, right)


def mul(left: Node, right: Node) -> Node:
    return binary(OP_MUL, left, right)


def neg(child: Node) -> Node:
    return unary(OP_NEG, child)


def scale(weight: float, child: Node) -> Node:
    return mul(const(float(weight)), child)


def sum_nodes(nodes: Sequence[Node]) -> Node:
    if not nodes:
        return const(0.0)
    result = nodes[0]
    for node in nodes[1:]:
        result = add(result, node)
    return result


def affine(a: float, b: float, child: Node | None = None) -> Node:
    base = var() if child is None else child
    return add(mul(const(float(a)), base), const(float(b)))


def safe_exp_array(z: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(z, -30.0, 30.0))


def evaluate(node: Node, x) -> np.ndarray | float:
    """Evaluate an expression exactly under the defined safe numerical ops."""
    x_arr = np.asarray(x, dtype=np.float64)

    def rec(current: Node) -> np.ndarray:
        op = current.op
        if op == OP_CONST:
            return np.zeros_like(x_arr, dtype=np.float64) + current.value
        if op == OP_VAR:
            return x_arr

        child_values = [rec(child) for child in current.children]

        with np.errstate(all="ignore"):
            if op == OP_ADD:
                result = child_values[0] + child_values[1]
            elif op == OP_MUL:
                result = child_values[0] * child_values[1]
            elif op == OP_NEG:
                result = -child_values[0]
            elif op == OP_SIN:
                result = np.sin(child_values[0])
            elif op == OP_COS:
                result = np.cos(child_values[0])
            elif op == OP_TANH:
                result = np.tanh(child_values[0])
            elif op == OP_EXP:
                result = safe_exp_array(child_values[0])
            elif op == OP_SOFTPLUS:
                result = np.logaddexp(0.0, np.clip(child_values[0], -60.0, 60.0))
            elif op == OP_RATIONAL:
                result = 1.0 / (1.0 + child_values[0] ** 2)
            elif op == OP_SQUARE:
                result = child_values[0] ** 2
            elif op == OP_CUBE:
                result = child_values[0] ** 3
            elif op == OP_LOG1P_SQ:
                result = np.log1p(child_values[0] ** 2)
            elif op == OP_SQRT1P_SQ:
                result = np.sqrt(1.0 + child_values[0] ** 2)
            elif op == OP_SINH:
                result = np.sinh(np.clip(child_values[0], -8.0, 8.0))
            elif op == OP_COSH:
                result = np.cosh(np.clip(child_values[0], -8.0, 8.0))
            elif op == OP_ATAN:
                result = np.arctan(child_values[0])
            elif op == OP_RECIP:
                denominator = child_values[0]
                result = np.where(np.abs(denominator) > 1e-12, 1.0 / denominator, np.nan)
            elif op == OP_LOG1P:
                argument = 1.0 + child_values[0]
                result = np.where(argument > 0.0, np.log(argument), np.nan)
            elif op == OP_SQRT:
                argument = child_values[0]
                result = np.where(argument >= 0.0, np.sqrt(argument), np.nan)
            else:
                raise ValueError(f"Unknown op: {op}")

        return np.asarray(result, dtype=np.float64)

    output = rec(node)
    if np.isscalar(x):
        return float(output)
    return output


def node_count(node: Node) -> int:
    return 1 + sum(node_count(child) for child in node.children)


def depth(node: Node) -> int:
    if not node.children:
        return 1
    return 1 + max(depth(child) for child in node.children)


def encode_prefix(node: Node, max_nodes: int = MAX_PROGRAM_NODES) -> Tuple[np.ndarray, np.ndarray, int]:
    ops: List[int] = []
    values: List[float] = []

    def visit(current: Node) -> None:
        ops.append(int(current.op))
        values.append(float(current.value if current.op == OP_CONST else 0.0))
        for child in current.children:
            visit(child)

    visit(node)
    if len(ops) > max_nodes:
        raise ValueError(f"Expression has {len(ops)} nodes; max_nodes={max_nodes}")

    op_array = np.zeros(max_nodes, dtype=np.uint8)
    value_array = np.zeros(max_nodes, dtype=np.float32)
    op_array[: len(ops)] = np.asarray(ops, dtype=np.uint8)
    value_array[: len(values)] = np.asarray(values, dtype=np.float32)
    return op_array, value_array, len(ops)


def evaluate_prefix(program_op: np.ndarray, program_value: np.ndarray, x):
    """Evaluate one stored prefix program without reconstructing Node objects."""
    ops = np.asarray(program_op)
    values = np.asarray(program_value, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)

    def parse(index: int) -> Tuple[np.ndarray, int]:
        op = int(ops[index])
        value = float(values[index])
        index += 1

        if op == OP_CONST:
            return np.zeros_like(x_arr) + value, index
        if op == OP_VAR:
            return x_arr, index
        if op == OP_PAD:
            raise ValueError("Unexpected PAD inside active prefix program")

        arity = OP_ARITY[op]
        children = []
        for _ in range(arity):
            child_value, index = parse(index)
            children.append(child_value)

        with np.errstate(all="ignore"):
            if op == OP_ADD:
                result = children[0] + children[1]
            elif op == OP_MUL:
                result = children[0] * children[1]
            elif op == OP_NEG:
                result = -children[0]
            elif op == OP_SIN:
                result = np.sin(children[0])
            elif op == OP_COS:
                result = np.cos(children[0])
            elif op == OP_TANH:
                result = np.tanh(children[0])
            elif op == OP_EXP:
                result = safe_exp_array(children[0])
            elif op == OP_SOFTPLUS:
                result = np.logaddexp(0.0, np.clip(children[0], -60.0, 60.0))
            elif op == OP_RATIONAL:
                result = 1.0 / (1.0 + children[0] ** 2)
            elif op == OP_SQUARE:
                result = children[0] ** 2
            elif op == OP_CUBE:
                result = children[0] ** 3
            elif op == OP_LOG1P_SQ:
                result = np.log1p(children[0] ** 2)
            elif op == OP_SQRT1P_SQ:
                result = np.sqrt(1.0 + children[0] ** 2)
            elif op == OP_SINH:
                result = np.sinh(np.clip(children[0], -8.0, 8.0))
            elif op == OP_COSH:
                result = np.cosh(np.clip(children[0], -8.0, 8.0))
            elif op == OP_ATAN:
                result = np.arctan(children[0])
            elif op == OP_RECIP:
                result = np.where(np.abs(children[0]) > 1e-12, 1.0 / children[0], np.nan)
            elif op == OP_LOG1P:
                argument = 1.0 + children[0]
                result = np.where(argument > 0.0, np.log(argument), np.nan)
            elif op == OP_SQRT:
                result = np.where(children[0] >= 0.0, np.sqrt(children[0]), np.nan)
            else:
                raise ValueError(op)
        return np.asarray(result, dtype=np.float64), index

    output, _ = parse(0)
    if np.isscalar(x):
        return float(output)
    return output


def to_string(node: Node, precision: int = 5) -> str:
    op = node.op
    if op == OP_CONST:
        return f"{node.value:.{precision}g}"
    if op == OP_VAR:
        return "x"
    if op == OP_ADD:
        return f"({to_string(node.children[0], precision)} + {to_string(node.children[1], precision)})"
    if op == OP_MUL:
        return f"({to_string(node.children[0], precision)} * {to_string(node.children[1], precision)})"
    if op == OP_NEG:
        return f"(-{to_string(node.children[0], precision)})"

    name = OP_NAMES[op]
    child = to_string(node.children[0], precision)
    if op == OP_RATIONAL:
        return f"1/(1+({child})^2)"
    if op == OP_SQUARE:
        return f"({child})^2"
    if op == OP_CUBE:
        return f"({child})^3"
    if op == OP_LOG1P_SQ:
        return f"log(1+({child})^2)"
    if op == OP_SQRT1P_SQ:
        return f"sqrt(1+({child})^2)"
    if op == OP_RECIP:
        return f"1/({child})"
    return f"{name}({child})"


def _nontrivial(rng: np.random.Generator, low: float, high: float, minimum_abs: float = 0.12) -> float:
    for _ in range(100):
        value = float(rng.uniform(low, high))
        if abs(value) >= minimum_abs:
            return value
    return minimum_abs


def random_primitive(rng: np.random.Generator) -> Tuple[Node, str]:
    kind = str(rng.choice([
        "linear", "sin", "cos", "tanh", "exp", "softplus",
        "rational", "square", "cube", "atan", "sinh", "cosh",
        "log1p", "sqrt", "recip",
    ], p=np.array([
        0.08, 0.11, 0.10, 0.09, 0.07, 0.07,
        0.08, 0.06, 0.04, 0.08, 0.05, 0.05,
        0.05, 0.04, 0.03,
    ]) / 1.0))

    if kind == "linear":
        return affine(_nontrivial(rng, -4.0, 4.0), rng.uniform(-1.5, 1.5)), kind
    if kind in {"sin", "cos"}:
        inside = affine(rng.uniform(0.5, 14.0), rng.uniform(-math.pi, math.pi))
        return unary(OP_SIN if kind == "sin" else OP_COS, inside), kind
    if kind == "tanh":
        return unary(OP_TANH, affine(_nontrivial(rng, -5.0, 5.0), rng.uniform(-1.5, 1.5))), kind
    if kind == "exp":
        return unary(OP_EXP, affine(rng.uniform(-3.5, 3.5), rng.uniform(-0.8, 0.8))), kind
    if kind == "softplus":
        return unary(OP_SOFTPLUS, affine(rng.uniform(-5.0, 5.0), rng.uniform(-1.5, 1.5))), kind
    if kind == "rational":
        return unary(OP_RATIONAL, affine(rng.uniform(-5.0, 5.0), rng.uniform(-1.5, 1.5))), kind
    if kind == "square":
        return unary(OP_SQUARE, affine(rng.uniform(-3.0, 3.0), rng.uniform(-1.0, 1.0))), kind
    if kind == "cube":
        return scale(0.25, unary(OP_CUBE, affine(rng.uniform(-2.5, 2.5), rng.uniform(-1.0, 1.0)))), kind
    if kind == "atan":
        return unary(OP_ATAN, affine(_nontrivial(rng, -6.0, 6.0), rng.uniform(-1.0, 1.0))), kind
    if kind in {"sinh", "cosh"}:
        inside = affine(rng.uniform(-3.0, 3.0), rng.uniform(-0.5, 0.5))
        return unary(OP_SINH if kind == "sinh" else OP_COSH, inside), kind
    if kind == "log1p":
        # 1 + a*x + b stays positive on [-0.5,0.5].
        a = _nontrivial(rng, -1.6, 1.6)
        b = rng.uniform(0.05, 0.8)
        return unary(OP_LOG1P, affine(a, b)), kind
    if kind == "sqrt":
        # a*x+b remains positive.
        a = _nontrivial(rng, -1.4, 1.4)
        b = rng.uniform(0.8, 1.8)
        return unary(OP_SQRT, affine(a, b)), kind
    if kind == "recip":
        # q+a*x has a fixed sign in the local domain.
        a = _nontrivial(rng, -1.5, 1.5)
        q = rng.choice([-1.0, 1.0]) * rng.uniform(1.4, 2.5)
        return unary(OP_RECIP, affine(a, q)), kind
    raise ValueError(kind)


def random_product_term(rng: np.random.Generator) -> Tuple[Node, str]:
    mode = str(rng.choice([
        "damped_sin", "damped_cos", "exp_cosh", "poly_cos",
        "sqrt_exp", "tanh_exp", "generic",
    ], p=[0.20, 0.20, 0.12, 0.12, 0.10, 0.10, 0.16]))

    if mode in {"damped_sin", "damped_cos"}:
        envelope = unary(OP_EXP, affine(-rng.uniform(0.05, 2.5), rng.uniform(-0.3, 0.3)))
        phase = affine(rng.uniform(1.0, 16.0), rng.uniform(-math.pi, math.pi))
        oscillation = unary(OP_SIN if mode == "damped_sin" else OP_COS, phase)
        return mul(envelope, oscillation), mode
    if mode == "exp_cosh":
        envelope = unary(OP_EXP, affine(-rng.uniform(0.05, 2.0), 0.0))
        shape = unary(OP_COSH, affine(rng.uniform(0.2, 2.5), rng.uniform(-0.3, 0.3)))
        return mul(envelope, shape), mode
    if mode == "poly_cos":
        polynomial = unary(OP_SQUARE if rng.random() < 0.6 else OP_CUBE, affine(rng.uniform(0.5, 2.5), rng.uniform(-0.8, 0.8)))
        oscillation = unary(OP_COS, affine(rng.uniform(1.0, 12.0), rng.uniform(-math.pi, math.pi)))
        return mul(polynomial, oscillation), mode
    if mode == "sqrt_exp":
        shape = unary(OP_SQRT, affine(rng.uniform(-1.2, 1.2), rng.uniform(0.9, 1.8)))
        envelope = unary(OP_EXP, affine(-rng.uniform(0.05, 2.0), 0.0))
        return mul(shape, envelope), mode
    if mode == "tanh_exp":
        shape = unary(OP_TANH, affine(rng.uniform(-5.0, 5.0), rng.uniform(-1.0, 1.0)))
        envelope = unary(OP_EXP, affine(-rng.uniform(0.05, 2.0), 0.0))
        return mul(shape, envelope), mode

    left, left_name = random_primitive(rng)
    right, right_name = random_primitive(rng)
    return mul(left, right), f"{left_name}_times_{right_name}"


def random_composition_term(rng: np.random.Generator) -> Tuple[Node, str]:
    inner, inner_name = random_primitive(rng)
    scaled_inner = affine(rng.uniform(0.2, 1.5), rng.uniform(-0.8, 0.8), inner)
    outer_name = str(rng.choice(
        ["sin", "cos", "tanh", "exp", "softplus", "rational", "atan"],
        p=[0.18, 0.16, 0.18, 0.10, 0.12, 0.12, 0.14],
    ))
    outer_op = {
        "sin": OP_SIN,
        "cos": OP_COS,
        "tanh": OP_TANH,
        "exp": OP_EXP,
        "softplus": OP_SOFTPLUS,
        "rational": OP_RATIONAL,
        "atan": OP_ATAN,
    }[outer_name]
    if outer_op == OP_EXP:
        scaled_inner = scale(0.35, scaled_inner)
    return unary(outer_op, scaled_inner), f"{outer_name}_of_{inner_name}"


def _weighted_term(rng: np.random.Generator, node: Node) -> Node:
    return scale(_nontrivial(rng, -2.0, 2.0), node)


def generate_additive_expression(rng: np.random.Generator) -> Tuple[Node, int, str]:
    count = int(rng.integers(2, 6))
    terms: List[Node] = [const(rng.uniform(-1.75, 1.75))]
    names = []
    for _ in range(count):
        primitive, name = random_primitive(rng)
        terms.append(_weighted_term(rng, primitive))
        names.append(name)
    return sum_nodes(terms), 0, "+".join(names)


def generate_product_expression(rng: np.random.Generator) -> Tuple[Node, int, str]:
    terms: List[Node] = [const(rng.uniform(-1.5, 1.5))]
    names = []
    for _ in range(int(rng.integers(1, 3))):
        product, name = random_product_term(rng)
        terms.append(_weighted_term(rng, product))
        names.append(name)
    if rng.random() < 0.65:
        primitive, name = random_primitive(rng)
        terms.append(_weighted_term(rng, primitive))
        names.append(name)
    return sum_nodes(terms), 100, "+".join(names)


def generate_composition_expression(rng: np.random.Generator) -> Tuple[Node, int, str]:
    terms: List[Node] = [const(rng.uniform(-1.5, 1.5))]
    names = []
    for _ in range(int(rng.integers(1, 4))):
        composition, name = random_composition_term(rng)
        terms.append(_weighted_term(rng, composition))
        names.append(name)
    if rng.random() < 0.45:
        primitive, name = random_primitive(rng)
        terms.append(_weighted_term(rng, primitive))
        names.append(name)
    return sum_nodes(terms), 200, "+".join(names)


def generate_mixed_expression(rng: np.random.Generator) -> Tuple[Node, int, str]:
    product, product_name = random_product_term(rng)
    composition, composition_name = random_composition_term(rng)
    primitive, primitive_name = random_primitive(rng)
    expression = sum_nodes([
        const(rng.uniform(-1.5, 1.5)),
        _weighted_term(rng, product),
        _weighted_term(rng, composition),
        _weighted_term(rng, primitive),
    ])
    return expression, 300, f"{product_name}+{composition_name}+{primitive_name}"


def generate_ieee_expression(rng: np.random.Generator, family_id: int | None = None) -> Tuple[Node, int, str]:
    if family_id is None:
        family_id = int(rng.integers(0, len(IEEE_FAMILY_NAMES)))
    name = IEEE_FAMILY_NAMES[family_id]
    x = var()

    if name == "damped_cosine":
        A = rng.uniform(0.5, 3.0); alpha = rng.uniform(0.05, 1.5)
        omega = rng.uniform(1.0, 15.0); phase = rng.uniform(-math.pi, math.pi)
        C = rng.uniform(-1.5, 1.5)
        expression = add(scale(A, mul(unary(OP_EXP, scale(-alpha, x)), unary(OP_COS, affine(omega, phase)))), const(-C))
    elif name == "damped_cosine_plus_cosine":
        A = rng.uniform(0.5, 2.5); alpha = rng.uniform(0.05, 1.2)
        w1 = rng.uniform(1.0, 12.0); w2 = rng.uniform(1.0, 12.0)
        B = rng.uniform(-2.0, 2.0); C = rng.uniform(-1.5, 1.5)
        expression = sum_nodes([
            scale(A, mul(unary(OP_EXP, scale(-alpha, x)), unary(OP_COS, scale(w1, x)))),
            scale(B, unary(OP_COS, affine(w2, rng.uniform(-math.pi, math.pi)))),
            const(-C),
        ])
    elif name == "asymmetric_polynomial":
        a2 = rng.uniform(-3.0, 3.0); a3 = rng.uniform(-3.0, 3.0); a4 = rng.uniform(-2.0, 2.0)
        C = rng.uniform(-1.0, 1.0)
        expression = sum_nodes([
            scale(a2, unary(OP_SQUARE, x)),
            scale(a3, unary(OP_CUBE, x)),
            scale(a4, unary(OP_SQUARE, unary(OP_SQUARE, x))),
            const(-C),
        ])
    elif name == "linear_plus_tanh":
        a1 = rng.uniform(-3.0, 3.0); a2 = rng.uniform(-3.0, 3.0)
        B = rng.uniform(0.5, 6.0); C = rng.uniform(-1.5, 1.5)
        expression = sum_nodes([scale(a1, x), scale(a2, unary(OP_TANH, scale(B, x))), const(-C)])
    elif name == "damped_sine":
        A = rng.uniform(0.5, 3.0); alpha = rng.uniform(0.05, 1.5)
        omega = rng.uniform(1.0, 15.0); phase = rng.uniform(-math.pi, math.pi)
        C = rng.uniform(-1.5, 1.5)
        expression = add(scale(A, mul(unary(OP_EXP, scale(-alpha, x)), unary(OP_SIN, affine(omega, phase)))), const(-C))
    elif name == "exp_times_cosh":
        A = rng.uniform(-1.0, 1.0); B = rng.uniform(0.5, 2.5)
        alpha = rng.uniform(0.05, 1.5); m = rng.uniform(0.2, 2.5); C = rng.uniform(-1.5, 1.5)
        expression = sum_nodes([const(A - C), scale(B, mul(unary(OP_EXP, scale(-alpha, x)), unary(OP_COSH, scale(m, x))))])
    elif name == "tanh_response":
        A = rng.uniform(0.5, 3.0); B = rng.uniform(0.5, 7.0); C = rng.uniform(-2.0, 2.0)
        expression = add(scale(A, unary(OP_TANH, scale(B, x))), const(-C))
    elif name == "activation_log":
        A = rng.uniform(-1.0, 1.0); B = rng.uniform(-3.0, 3.0)
        C = rng.uniform(-2.0, 2.0); alpha = _nontrivial(rng, -1.6, 1.6); D = rng.uniform(-1.5, 1.5)
        expression = sum_nodes([const(A - D), scale(B, x), scale(C, unary(OP_LOG1P, scale(alpha, x)))])
    elif name == "arrhenius_reciprocal":
        A = rng.uniform(0.5, 3.0); E = rng.uniform(0.1, 3.0); q = rng.uniform(1.1, 2.5); C = rng.uniform(0.0, 2.5)
        reciprocal = unary(OP_RECIP, add(const(q), x))
        expression = add(scale(A, unary(OP_EXP, scale(-E, reciprocal))), const(-C))
    elif name == "diode_exponential":
        I0 = rng.uniform(0.2, 2.5); beta = rng.uniform(0.5, 5.0); C = rng.uniform(-1.5, 3.0)
        expression = add(scale(I0, add(unary(OP_EXP, scale(beta, x)), const(-1.0))), const(-C))
    elif name == "michaelis_menten":
        vmax = rng.uniform(0.5, 4.0); K = rng.uniform(0.8, 2.5); C = rng.uniform(-2.0, 2.0)
        fraction = mul(x, unary(OP_RECIP, add(const(K), x)))
        expression = add(scale(vmax, fraction), const(-C))
    else:
        raise ValueError(name)

    return expression, 400 + family_id, name


def sample_expression(rng: np.random.Generator, group: int) -> Tuple[Node, int, str]:
    if group == GROUP_ADDITIVE:
        return generate_additive_expression(rng)
    if group == GROUP_PRODUCT:
        return generate_product_expression(rng)
    if group == GROUP_COMPOSITION:
        return generate_composition_expression(rng)
    if group == GROUP_MIXED:
        return generate_mixed_expression(rng)
    if group == GROUP_IEEE:
        return generate_ieee_expression(rng)
    raise ValueError(group)


def validate_program(program_op: np.ndarray, node_count_value: int) -> None:
    active = np.asarray(program_op[:node_count_value], dtype=np.int64)
    required = 1
    for op in active:
        required -= 1
        if required < 0:
            raise ValueError("Invalid prefix program: too many completed nodes")
        required += OP_ARITY[int(op)]
    if required != 0:
        raise ValueError(f"Invalid prefix program: unfilled child slots={required}")
