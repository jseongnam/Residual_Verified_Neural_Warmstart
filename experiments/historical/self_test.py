#!/usr/bin/env python3
"""Dependency-light structural and gauge-identity checks (no GPU needed)."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent


def load(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m


def main():
    files=list(HERE.glob("*.py"))+list((HERE/"core_sources").glob("*.py"))+list((HERE/"affine_current").glob("*.py"))
    for path in files: ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
    expr=load(HERE/"core_sources/expression_program.py","selftest_expr")
    gauge=load(HERE/"gauge_randomize_program_shards.py","selftest_gauge")
    node=expr.add(expr.unary(expr.OP_SIN,expr.affine(1.7,.2)),expr.scale(.3,expr.unary(expr.OP_CUBE,expr.var())))
    op,val,count=expr.encode_prefix(node)
    decoded,end=gauge.parse_node(expr,op[:count],val[:count]); assert end==count
    for q in (-13.2,.0,8.7):
        shifted=gauge.shift_variables(expr,decoded,q)
        x=np.linspace(-2,2,31)
        assert np.allclose(expr.evaluate(shifted,x+q),expr.evaluate(decoded,x),rtol=2e-6,atol=2e-6)
    print(f"PASS: parsed {len(files)} Python files; gauge identity verified")


if __name__=="__main__": main()
