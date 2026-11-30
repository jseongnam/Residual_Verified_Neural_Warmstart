#!/usr/bin/env python3
"""Matched affine-shortcut baselines for the RV-GC IEEE Access revision.

This program reuses the frozen Stage-2 data, model centers, exact evaluator,
and safeguarded Newton implementation. It adds two deterministic centers:

    affine_raw:      c = -b / a
    affine_rounded:  c = rint(clip(-b / a, -64, 64))

For each center it evaluates the exact same ordered B=1, B=9, and B=10
rescue prefixes used by RV-GC. It never reads root labels while solving.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

from matched_core import (
    COUNT_KEYS,
    CountedRuntime,
    IntegrityError,
    Meter,
    accepted,
    ids_of,
    ladder,
    offsets10,
    sha_file,
    subset,
    wilson,
    write_csv,
    write_json,
)
from stage3_inputs import environment, load_archive, prepare, require

BUDGETS = (1, 9, 10)
METHODS = ("global_center", "affine_raw", "affine_rounded")


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", choices=("inspect", "smoke", "full"), default="inspect")
    p.add_argument("--project", type=Path, default=Path("/root/project/dataset/math_agent_0731"))
    p.add_argument(
        "--stage2-root",
        type=Path,
        default=Path("/root/project/dataset/rvnws_revision/results/global_center_finalization/fresh_stage2"),
    )
    p.add_argument("--draw", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frozen-policy", type=Path)
    p.add_argument("--evaluator", type=Path)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--expected-n", type=int, default=10_000)
    p.add_argument("--smoke-samples", type=int, default=64)
    p.add_argument("--bootstrap-repeats", type=int, default=2_000)
    p.add_argument("--bootstrap-seed", type=int, default=7_304_021)
    p.add_argument("--center-clip", type=float, default=64.0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    for key in ("project", "stage2_root", "out"):
        setattr(a, key, getattr(a, key).expanduser().resolve())
    if a.frozen_policy:
        a.frozen_policy = a.frozen_policy.expanduser().resolve()
    if a.evaluator:
        a.evaluator = a.evaluator.expanduser().resolve()
    if a.benchmark:
        a.benchmark = a.benchmark.expanduser().resolve()
    if min(a.expected_n, a.smoke_samples, a.bootstrap_repeats) < 1:
        p.error("Counts must be positive.")
    if not math.isfinite(a.center_clip) or a.center_clip <= 0:
        p.error("--center-clip must be positive and finite.")
    if a.out == a.stage2_root or a.stage2_root in a.out.parents:
        p.error("Output must be outside the immutable Stage-2 directory.")
    return a


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def operational_affine_center(inp, i: int, rounded: bool, center_clip: float) -> float:
    """Use the already-loaded operational a,b values (float32 promoted to float64)."""
    a = float(np.asarray(inp["spec"]["affine_a"])[i])
    b = float(np.asarray(inp["spec"]["affine_b"])[i])
    if not math.isfinite(a) or not math.isfinite(b) or a == 0.0:
        return math.nan
    center = -b / a
    if rounded:
        # Match the manuscript's neural decode: clip to decode range, then round.
        center = float(np.rint(np.clip(center, -center_clip, center_clip)))
    return center


def centers_for(method: str, inp, center_clip: float) -> np.ndarray:
    n = len(inp["center"])
    if method == "global_center":
        center = np.asarray(inp["center"], dtype=np.float64).copy()
    elif method == "affine_raw":
        center = np.asarray(
            [operational_affine_center(inp, i, False, center_clip) for i in range(n)],
            dtype=np.float64,
        )
    elif method == "affine_rounded":
        center = np.asarray(
            [operational_affine_center(inp, i, True, center_clip) for i in range(n)],
            dtype=np.float64,
        )
    else:
        raise IntegrityError(f"Unknown method: {method}")
    return center


def run_method(method: str, inp, runtime, solver, args) -> dict[int, dict[str, np.ndarray]]:
    n = len(inp["center"])
    center_values = centers_for(method, inp, args.center_clip)
    records = {budget: [] for budget in BUDGETS}
    started = time.perf_counter()

    for i in range(n):
        row = subset(inp["spec"], np.asarray([i], dtype=np.int64))
        meter = Meter(row, inp["lo"][i], inp["hi"][i])
        midpoint = 0.5 * (meter.lo + meter.hi)
        center = float(center_values[i])
        center_invalid = not math.isfinite(center)
        if center_invalid:
            center = midpoint
        seeds = offsets10(center, midpoint)
        snapshots = ladder(
            runtime,
            solver,
            meter,
            seeds,
            BUDGETS,
            inp["tol"],
            inp["maxiter"],
        )
        clipped = np.clip(seeds, meter.lo, meter.hi)
        for budget, rec in snapshots.items():
            used = int(rec["attempts"])
            rec.update(
                initial_center=float(center),
                affine_center_invalid=int(center_invalid),
                duplicate_seed_slots_in_budget=budget - len(np.unique(clipped[:budget])),
                duplicate_seed_slots_attempted=used - len(np.unique(clipped[:used])),
                terminal_midpoint_attempted=int(used == 10),
                sampling_no_finite_valid_value_fallback=0,
            )
            records[budget].append(rec)
        if (i + 1) % 500 == 0 or i + 1 == n:
            elapsed = time.perf_counter() - started
            print(f"[{method}] {i+1}/{n} elapsed={elapsed:.1f}s", flush=True)

    output = {}
    for budget, rows in records.items():
        keys = list(rows[0])
        require(all(list(row) == keys for row in rows), "Inconsistent result record schema.")
        arr = {key: np.asarray([row[key] for row in rows]) for key in keys}
        arr["equation_id"] = np.asarray(inp["spec"]["equation_id"])
        arr["family_id"] = np.asarray(inp["family"])
        arr["draw_id"] = np.full(n, args.draw, dtype=np.int16)
        arr["generator_seed"] = np.full(n, inp["draw_seed"], dtype=np.int64)
        arr["nf_proposal_accounted"] = np.zeros(n, dtype=np.int64)
        arr["nf_total_accounted"] = (
            arr["nf_search"] + arr["nf_correction"] + arr["nf_verification"]
        )
        arr["seed_budget"] = np.full(n, budget, dtype=np.int16)
        arr["center_kind"] = np.full(
            n,
            {"global_center": 0, "affine_raw": 1, "affine_rounded": 2}[method],
            dtype=np.int8,
        )
        output[budget] = arr
    return output


def equal_with_nan(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    equal = a == b
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        equal |= np.isnan(a) & np.isnan(b)
    return bool(np.all(equal))


def verify_frozen_reference(inp, current: dict[str, np.ndarray], out: Path):
    ref = inp["reference"]
    require(ids_of(current) == ids_of(ref), "Frozen reference ID order differs.")
    fields = list(COUNT_KEYS) + [
        "x_final",
        "solver_residual",
        "residual",
        "success",
        "iterations_solver_reported",
        "attempts",
        "corrector_direct_f_requests",
        "derivative_requests",
        "nf_total_accounted",
        "nf_proposal_accounted",
    ]
    report = {}
    mismatches = []
    for field in fields:
        require(field in current and field in ref, f"Reference field missing: {field}")
        ok = equal_with_nan(current[field], ref[field])
        report[field] = ok
        if not ok:
            mismatches.append(field)
    payload = {
        "status": "pass" if not mismatches else "mismatch",
        "draw_id": int(inp["manifest"]["draw_id"]),
        "n": len(current["success"]),
        "checked_fields": report,
        "mismatch_fields": mismatches,
        "comparison": "exact equality with NaNs treated as equal",
    }
    write_json(out / "audit" / "stage2_reference_replay.json", payload)
    require(not mismatches, "Frozen RV-GC replay differs from Stage 2; affine results are not reportable.")


def finite_quantile(values, q):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if len(values) else None


def summarize(name: str, kind: str, budget: int, arr: dict[str, np.ndarray]) -> dict:
    success = arr["success"].astype(bool)
    n = len(success)
    count = int(success.sum())
    low, high = wilson(count, n)
    return {
        "method": name,
        "kind": kind,
        "budget": budget,
        "draw_id": int(arr["draw_id"][0]),
        "generator_seed": int(arr["generator_seed"][0]),
        "n": n,
        "success_count": count,
        "failure_count": n - count,
        "success_rate": count / n,
        "wilson95_low": low,
        "wilson95_high": high,
        "nf_total_mean": float(np.mean(arr["nf_total_accounted"])),
        "nf_total_median": float(np.median(arr["nf_total_accounted"])),
        "nf_total_p90": float(np.percentile(arr["nf_total_accounted"], 90)),
        "nf_total_p99": float(np.percentile(arr["nf_total_accounted"], 99)),
        "nf_total_max": int(np.max(arr["nf_total_accounted"])),
        "nd_mean": float(np.mean(arr["nd_requested"])),
        "nd_p90": float(np.percentile(arr["nd_requested"], 90)),
        "nd_p99": float(np.percentile(arr["nd_requested"], 99)),
        "attempts_mean": float(np.mean(arr["attempts"])),
        "residual_nonfinite_count": int(np.sum(~np.isfinite(arr["residual"]))),
        "residual_median_finite": finite_quantile(arr["residual"], 0.5),
        "residual_p90_finite": finite_quantile(arr["residual"], 0.9),
        "residual_p99_finite": finite_quantile(arr["residual"], 0.99),
        "affine_center_invalid_count": int(np.sum(arr["affine_center_invalid"])),
        "cost_scope": "correction/rescue plus one independent final gate; center uses zero f queries",
    }


def holm_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * float(values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted


def paired_comparison(
    a,
    b,
    a_name: str,
    b_name: str,
    repeats: int,
    seed: int,
):
    from scipy.stats import binomtest

    require(ids_of(a) == ids_of(b), "Paired methods have different equation order.")
    sa, sb = a["success"].astype(bool), b["success"].astype(bool)
    a_only = int(np.sum(sa & ~sb))
    b_only = int(np.sum(~sa & sb))
    discordant = a_only + b_only
    mcnemar = float(binomtest(b_only, discordant, 0.5).pvalue) if discordant else 1.0

    differences = np.column_stack(
        (
            sb.astype(float) - sa.astype(float),
            b["nf_total_accounted"].astype(float) - a["nf_total_accounted"].astype(float),
            b["nd_requested"].astype(float) - a["nd_requested"].astype(float),
        )
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(sa)
    boot_parts = []
    for start in range(0, repeats, 32):
        size = min(32, repeats - start)
        indices = rng.integers(0, n, size=(size, n))
        boot_parts.append(differences[indices].mean(axis=1))
    boot = np.concatenate(boot_parts, axis=0)

    row = {
        "method_A": a_name,
        "method_B": b_name,
        "difference_direction": "B_minus_A",
        "n": n,
        "A_only_success": a_only,
        "B_only_success": b_only,
        "both_success": int(np.sum(sa & sb)),
        "both_fail": int(np.sum(~sa & ~sb)),
        "mcnemar_exact_two_sided_p": mcnemar,
        "bootstrap_repeats": repeats,
        "inference_scope": "paired equations on one fixed draw",
    }
    for column, key in enumerate(("success_rate", "nf_total", "nd")):
        row[f"{key}_difference"] = float(np.mean(differences[:, column]))
        row[f"{key}_difference_ci95_low"] = float(np.quantile(boot[:, column], 0.025))
        row[f"{key}_difference_ci95_high"] = float(np.quantile(boot[:, column], 0.975))
    return row


def per_family_rows(method_name, arr):
    output = []
    for family in np.unique(arr["family_id"]):
        mask = arr["family_id"] == family
        n = int(np.sum(mask))
        success = int(np.sum(arr["success"][mask]))
        low, high = wilson(success, n)
        output.append(
            {
                "method": method_name,
                "draw_id": int(arr["draw_id"][0]),
                "family_id": str(family),
                "n": n,
                "success_count": success,
                "failure_count": n - success,
                "success_rate": success / n,
                "wilson95_low": low,
                "wilson95_high": high,
                "nf_total_mean": float(np.mean(arr["nf_total_accounted"][mask])),
                "nd_mean": float(np.mean(arr["nd_requested"][mask])),
            }
        )
    return output


def write_failure_rows(method_name, arr):
    result = []
    ids = ids_of(arr)
    for i in np.flatnonzero(~arr["success"].astype(bool)):
        result.append(
            {
                "method": method_name,
                "draw_id": int(arr["draw_id"][i]),
                "generator_seed": int(arr["generator_seed"][i]),
                "equation_id": ids[i],
                "family_id": str(arr["family_id"][i]),
                "initial_center": float(arr["initial_center"][i]),
                "x_final": float(arr["x_final"][i]),
                "residual": float(arr["residual"][i]),
                "attempts": int(arr["attempts"][i]),
                "nf_total": int(arr["nf_total_accounted"][i]),
                "nd": int(arr["nd_requested"][i]),
            }
        )
    return result


def plot_results(out: Path, summaries: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "global_center": ("o", "#1f77b4", "RV-GC"),
        "affine_raw": ("s", "#d62728", r"Affine raw $-b/a$"),
        "affine_rounded": ("^", "#2ca02c", r"Affine rounded $-b/a$"),
    }
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for kind, (marker, color, label) in styles.items():
        rows = sorted((row for row in summaries if row["kind"] == kind), key=lambda row: row["budget"])
        ax.plot(
            [row["nf_total_mean"] for row in rows],
            [100 * row["success_rate"] for row in rows],
            marker=marker,
            color=color,
            label=label,
        )
        for row in rows:
            ax.annotate(f'B={row["budget"]}', (row["nf_total_mean"], 100 * row["success_rate"]),
                        xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel(r"Complete original-function evaluations per equation ($N_f$)")
    ax.set_ylabel("Verified success (%)")
    ax.set_title(f'Affine shortcut matched comparison, draw {summaries[0]["draw_id"]}')
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "affine_cost_success.pdf")
    fig.savefig(out / "affine_cost_success.png", dpi=220)
    plt.close(fig)


def protocol_payload(args, inp, env):
    source_paths = [Path(__file__).resolve(), Path(__file__).with_name("matched_core.py"),
                    Path(__file__).with_name("stage3_inputs.py")]
    return {
        "schema": "affine_shortcut_matched_v1",
        "mode": args.mode,
        "draw_id": args.draw,
        "generator_seed": inp["draw_seed"],
        "n": len(inp["center"]),
        "budgets": list(BUDGETS),
        "methods": list(METHODS),
        "affine_raw_center": "-float64(float32(b)) / float64(float32(a))",
        "affine_rounded_center": f"rint(clip(-b/a, {-args.center_clip}, {args.center_clip}))",
        "seed_order": ["center", "center+0.25", "center-0.25", "center+0.5", "center-0.5",
                       "center+1", "center-1", "center+2", "center-2", "midpoint"],
        "tol": inp["tol"],
        "maxiter": inp["maxiter"],
        "frozen_policy_budget": inp["budget"],
        "function_count": "all scalar f calls in correction/rescue plus one independent final gate",
        "root_labels_used_for_solving": False,
        "method_selection_performed": False,
        "environment": env,
        "source_sha256": {path.name: sha_file(path) for path in source_paths},
        "stage2_input_manifest": inp["manifest"],
    }


def main():
    args = parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"Output exists and is non-empty: {args.out}. Use --overwrite or another directory.")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    status_path = args.out / "run_status.json"
    status = {"status": "running", "draw_id": args.draw, "mode": args.mode, "started_unix": time.time()}
    write_json(status_path, status)

    try:
        env = environment()
        write_json(args.out / "audit" / "environment.json", env)
        inp = prepare(args)
        if args.mode == "smoke":
            # prepare() already chooses a deterministic hash-selected smoke subset.
            pass
        protocol = protocol_payload(args, inp, env)
        encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":"), default=str).encode()
        protocol["fingerprint"] = hashlib.sha256(encoded).hexdigest()
        write_json(args.out / "protocol.json", protocol)
        if args.mode == "inspect":
            status.update(status="ok", completed="input_and_hash_checks_only", ended_unix=time.time())
            write_json(status_path, status)
            print("[OK] Input and Stage-2 binding checks passed. Re-run with --mode smoke or --mode full.")
            return

        all_arrays = {}
        summaries = []
        with CountedRuntime(inp["ev"]) as runtime:
            for method in METHODS:
                results = run_method(method, inp, runtime, inp["bm"].safeguarded_newton, args)
                for budget, arr in results.items():
                    name = f"{method}_b{budget}"
                    all_arrays[name] = arr
                    save_npz_atomic(args.out / "predictions" / f"{name}.npz", arr)
                    summaries.append(summarize(name, method, budget, arr))

        frozen_name = f'global_center_b{inp["budget"]}'
        require(frozen_name in all_arrays, f"Frozen budget result missing: {frozen_name}")
        verify_frozen_reference(inp, all_arrays[frozen_name], args.out)
        write_csv(args.out / "summary_by_method.csv", summaries)

        comparisons = []
        comparison_pairs = []
        for budget in BUDGETS:
            comparison_pairs += [
                (f"global_center_b{budget}", f"affine_raw_b{budget}"),
                (f"global_center_b{budget}", f"affine_rounded_b{budget}"),
                (f"affine_raw_b{budget}", f"affine_rounded_b{budget}"),
            ]
        for index, (a_name, b_name) in enumerate(comparison_pairs):
            comparisons.append(
                paired_comparison(
                    all_arrays[a_name], all_arrays[b_name], a_name, b_name,
                    args.bootstrap_repeats, args.bootstrap_seed + index,
                )
            )
        adjusted = holm_adjust([row["mcnemar_exact_two_sided_p"] for row in comparisons])
        for row, value in zip(comparisons, adjusted):
            row["mcnemar_p_holm_across_reported_pairs"] = float(value)
        write_csv(args.out / "paired_comparisons.csv", comparisons)

        family_rows, failures = [], []
        for name, arr in all_arrays.items():
            family_rows.extend(per_family_rows(name, arr))
            failures.extend(write_failure_rows(name, arr))
        write_csv(args.out / "per_family.csv", family_rows)
        write_csv(args.out / "failure_cases.csv", failures)
        plot_results(args.out, summaries)

        hashes = {}
        for path in sorted(args.out.rglob("*")):
            if path.is_file() and path != status_path:
                hashes[str(path.relative_to(args.out))] = sha_file(path)
        write_json(args.out / "result_sha256.json", hashes)
        status.update(
            status="ok",
            completed="matched_global_and_affine_baselines",
            frozen_reference_replay="pass",
            ended_unix=time.time(),
            protocol_fingerprint=protocol["fingerprint"],
        )
        write_json(status_path, status)

        print("\nRESULTS")
        for row in summaries:
            print(
                f'{row["method"]:28s} success={row["success_count"]}/{row["n"]} '
                f'Nf={row["nf_total_mean"]:.4f} Nd={row["nd_mean"]:.4f}'
            )
        print("[DONE]", args.out)
    except BaseException as exc:
        trace = traceback.format_exc()
        print(trace, file=sys.stderr)
        (args.out / "error_traceback.txt").write_text(trace, encoding="utf-8")
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc), ended_unix=time.time())
        write_json(status_path, status)
        raise


if __name__ == "__main__":
    main()
