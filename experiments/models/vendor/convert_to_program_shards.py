#!/usr/bin/env python3
"""Add prefix-program tensors to every generator shard without changing rows."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def atomic_npz(path: Path, payload: dict[str, np.ndarray], compressed: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    writer = np.savez_compressed if compressed else np.savez
    writer(temporary, **payload)
    os.replace(temporary, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--core-dir", type=Path, default=Path(__file__).parent / "core_sources")
    p.add_argument("--compressed", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    inp, out = args.input_dir.resolve(), args.output_dir.resolve()
    if inp == out:
        p.error("input-dir and output-dir must differ")

    core = args.core_dir.resolve()
    os.environ["PROJECT_ROOT"] = str(core.parent)
    os.environ["BASE_EVALUATOR"] = str(core / "evaluate_global_local_pipeline.py")
    os.environ["EXPRESSION_RUNTIME"] = str(core / "expression_program.py")
    os.environ["COMPLEX_RUNTIME"] = str(core / "complex_equation_runtime.py")
    ev = import_file(core / "evaluate_program_global_local_pipeline.py", "conversion_evaluator")
    records = []
    for source in sorted(inp.glob("*_shard_*.npz")):
        target = out / source.name
        if target.exists() and not args.overwrite:
            records.append({"source": str(source), "target": str(target), "skipped": True})
            continue
        converted = ev.load_test_data([str(source)], max_samples=0)
        with np.load(source, allow_pickle=False) as z:
            payload = {key: np.asarray(z[key]) for key in z.files}
        n = len(payload["equation_id"])
        for key in ("program_op", "program_value", "program_node_count", "program_source_kind"):
            value = np.asarray(converted[key])
            if len(value) != n:
                raise RuntimeError(f"row mismatch for {source.name}:{key}")
            payload[key] = value
        atomic_npz(target, payload, args.compressed)
        records.append({
            "source": str(source), "source_sha256": sha256(source),
            "target": str(target), "target_sha256": sha256(target), "n": n,
        })
        print(f"[OK] {source.name}: {n}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    source_manifest = inp / "manifest.json"
    if source_manifest.exists():
        shutil.copy2(source_manifest, out / "source_generator_manifest.json")
    manifest = {
        "schema": "rv_gc_program_conversion_v1",
        "row_order": "unchanged",
        "root_labels_used_as_model_input": False,
        "conversion_code": str((args.core_dir / "evaluate_program_global_local_pipeline.py").resolve()),
        "conversion_code_sha256": sha256((args.core_dir / "evaluate_program_global_local_pipeline.py").resolve()),
        "shards": records,
    }
    (out / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
