#!/usr/bin/env python3
"""Matched B=1/9/10 root-solving evaluation on any compatible test corpus.

Root labels are loaded only after solving for diagnostics.  Solver proposals
use equation fields, declared bounds, affine controls, or checkpoint outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "affine_current"))
from matched_core import (CountedRuntime, Meter, accepted, ladder, numerical_spec,
                          offsets10, subset, valid_bounds, wilson)


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def atomic_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, path)


def stable_permutation(ids: np.ndarray, seed: int) -> np.ndarray:
    keys = []
    for i, value in enumerate(ids):
        digest = hashlib.sha256(f"affine-permutation:{seed}:{value}".encode()).digest()
        keys.append((digest, i))
    return np.asarray([i for _, i in sorted(keys)], dtype=np.int64)


def load_centers(args, data, evaluator, interval_module, device) -> dict[str, np.ndarray]:
    n = len(data["equation_id"])
    lo, hi = valid_bounds(numerical_spec(data), args.domain_min, args.domain_max)
    model_a = np.asarray(data.get("model_affine_a", data["affine_a"]), float)
    model_b = np.asarray(data.get("model_affine_b", data["affine_b"]), float)
    centers = {
        "midpoint": (lo + hi) / 2.0,
        "affine_raw": -model_b / model_a,
    }
    centers["affine_rounded"] = np.rint(np.clip(centers["affine_raw"], -args.center_clip, args.center_clip))
    for item in args.checkpoint:
        label, separator, checkpoint = item.partition("=")
        if not separator or not label:
            raise ValueError("--checkpoint must be LABEL=PATH")
        predicted, nearest, _ = evaluator.predict_intervals(
            data, checkpoint, interval_module, device, 1, args.interval_batch_size,
        )
        centers[f"model_{label}"] = np.asarray(predicted[:, 0], dtype=float)
        if args.permute_affine:
            order = stable_permutation(np.asarray(data["equation_id"]), args.permutation_seed)
            perturbed = dict(data)
            perturbed["model_affine_a"] = model_a[order]
            perturbed["model_affine_b"] = model_b[order]
            pp, _, _ = evaluator.predict_intervals(
                perturbed, checkpoint, interval_module, device, 1, args.interval_batch_size,
            )
            centers[f"diagnostic_permuted_affine_{label}"] = np.asarray(pp[:, 0], dtype=float)
    if args.methods:
        wanted = set(args.methods.split(","))
        centers = {k: v for k, v in centers.items() if k in wanted or k.startswith("model_") or k.startswith("diagnostic_")}
    return centers


def center_diagnostics(method: str, center: np.ndarray, data: dict) -> dict:
    roots = np.asarray(data["roots_all"], float)
    counts = np.asarray(data["root_count"], int)
    target = np.asarray(data["target_centers"], int)
    mask = np.asarray(data["target_mask"], bool)
    affine = np.rint(np.clip(
        -np.asarray(data.get("model_affine_b", data["affine_b"]), float)
        / np.asarray(data.get("model_affine_a", data["affine_a"]), float), -64, 64))
    distance = np.empty(len(center), float)
    exact = np.zeros(len(center), bool)
    for i in range(len(center)):
        valid = target[i][mask[i]]
        distance[i] = np.min(np.abs(valid - center[i])) if len(valid) else np.nan
        exact[i] = bool(np.any(valid == center[i]))
    return {
        "method": method, "n": len(center), "target_center_exact_rate": float(exact.mean()),
        "target_center_within_1_rate": float(np.mean(distance <= 1)),
        "target_center_mae": float(np.nanmean(distance)),
        "equals_rounded_affine_rate": float(np.mean(center == affine)),
        "mean_abs_center": float(np.mean(np.abs(center))),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--core-dir", type=Path, default=HERE / "core_sources")
    p.add_argument("--checkpoint", action="append", default=[], help="repeat LABEL=PATH")
    p.add_argument("--methods", default="midpoint,affine_raw,affine_rounded")
    p.add_argument("--budgets", default="1,9,10")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--interval-batch-size", type=int, default=4096)
    p.add_argument("--domain-min", type=float, default=-48.0)
    p.add_argument("--domain-max", type=float, default=48.0)
    p.add_argument("--center-clip", type=float, default=64.0)
    p.add_argument("--tol", type=float, default=1e-10)
    p.add_argument("--maxiter", type=int, default=20)
    p.add_argument("--permute-affine", action="store_true")
    p.add_argument("--permutation-seed", type=int, default=88421)
    args = p.parse_args()

    core = args.core_dir.resolve()
    os.environ["PROJECT_ROOT"] = str(core.parent)
    os.environ["BASE_EVALUATOR"] = str(core / "evaluate_global_local_pipeline.py")
    os.environ["EXPRESSION_RUNTIME"] = str(core / "expression_program.py")
    os.environ["COMPLEX_RUNTIME"] = str(core / "complex_equation_runtime.py")
    ev = import_file(core / "evaluate_program_global_local_pipeline.py", "matched_program_evaluator")
    bm = import_file(core / "benchmark_classical_root_baselines.py", "matched_newton_source")
    train = import_file(core / "train_global_interval_program.py", "matched_interval_train")
    files = ev.discover_test_shards(str(args.data_dir.resolve()))
    data = ev.load_test_data(files, max_samples=args.max_samples)
    spec = numerical_spec(data)
    lo, hi = valid_bounds(spec, args.domain_min, args.domain_max)
    device = ev.torch.device(args.device if args.device.startswith("cuda") and ev.torch.cuda.is_available() else "cpu")
    centers = load_centers(args, data, ev, train, device)
    budgets = sorted(set(int(x) for x in args.budgets.split(",")))
    if not budgets or budgets[0] < 1 or budgets[-1] > 10:
        p.error("budgets must be prefixes within 1..10")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_rows = [center_diagnostics(k, v, data) for k, v in centers.items()]
    write_csv(args.out_dir / "center_diagnostics.csv", diagnostic_rows)

    summaries = []
    runtime = CountedRuntime(ev)
    with runtime:
        for method, center_values in centers.items():
            records = {b: [] for b in budgets}
            started = time.time()
            for i, center in enumerate(center_values):
                row = subset(spec, np.asarray([i]))
                meter = Meter(row, lo[i], hi[i])
                midpoint = (lo[i] + hi[i]) / 2.0
                if not math.isfinite(float(center)):
                    center = midpoint
                snapshots = ladder(runtime, bm.safeguarded_newton, meter, offsets10(float(center), midpoint), budgets, args.tol, args.maxiter)
                for b, rec in snapshots.items():
                    rec["equation_id"] = np.asarray(data["equation_id"])[i]
                    rec["template_id"] = np.asarray(data["template_id"])[i]
                    rec["initial_center"] = center
                    rec["nf_total_accounted"] = rec["nf_search"] + rec["nf_correction"] + rec["nf_verification"]
                    records[b].append(rec)
                if (i + 1) % 500 == 0 or i + 1 == len(center_values):
                    print(f"[{method}] {i+1}/{len(center_values)} {time.time()-started:.1f}s", flush=True)
            for b, rows in records.items():
                payload = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
                atomic_npz(args.out_dir / "predictions" / f"{method}_b{b}.npz", payload)
                success = np.asarray(payload["success"], bool)
                ci = wilson(int(success.sum()), len(success))
                summaries.append({
                    "method": method, "budget": b, "n": len(success), "successes": int(success.sum()),
                    "success_rate": float(success.mean()), "wilson95_low": ci[0], "wilson95_high": ci[1],
                    "nf_total_mean": float(np.mean(payload["nf_total_accounted"])),
                    "nd_mean": float(np.mean(payload["nd_requested"])),
                    "attempts_mean": float(np.mean(payload["attempts"])),
                    "diagnostic_not_solver_claim": method.startswith("diagnostic_"),
                })
    write_csv(args.out_dir / "method_summary.csv", summaries)
    (args.out_dir / "run_manifest.json").write_text(json.dumps({
        "schema": "rv_gc_matched_additional_v1", "data_files": files,
        "n": len(data["equation_id"]), "budgets": budgets, "tol": args.tol,
        "maxiter": args.maxiter, "domain": [args.domain_min, args.domain_max],
        "methods": list(centers), "permutation_is_diagnostic_only": True,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
