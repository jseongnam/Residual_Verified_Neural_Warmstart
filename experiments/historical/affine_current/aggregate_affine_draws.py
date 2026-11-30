#!/usr/bin/env python3
"""Aggregate completed draw-0/1/2 affine baseline outputs without pooling draw uncertainty."""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--draw-dir", type=Path, action="append", required=True,
                   help="Completed output directory; pass exactly three times.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if len(args.draw_dir) != 3:
        p.error("Pass three --draw-dir values, one for each draw.")
    args.out.mkdir(parents=True, exist_ok=True)

    summaries, pairs = [], []
    seen = set()
    for directory in args.draw_dir:
        status = json.loads((directory / "run_status.json").read_text())
        if status.get("status") != "ok" or status.get("frozen_reference_replay") != "pass":
            raise RuntimeError(f"Incomplete or invalid run: {directory}")
        rows = read_csv(directory / "summary_by_method.csv")
        draw_ids = {int(row["draw_id"]) for row in rows}
        if len(draw_ids) != 1:
            raise RuntimeError(f"Mixed draw IDs: {directory}")
        draw = next(iter(draw_ids))
        if draw in seen:
            raise RuntimeError(f"Duplicate draw: {draw}")
        seen.add(draw)
        summaries.extend(rows)
        for row in read_csv(directory / "paired_comparisons.csv"):
            row["draw_id"] = draw
            pairs.append(row)
    if seen != {0, 1, 2}:
        raise RuntimeError(f"Expected draws 0,1,2; got {sorted(seen)}")

    write_csv(args.out / "all_draw_method_results.csv", summaries)
    write_csv(args.out / "all_draw_paired_comparisons.csv", pairs)
    methods = sorted({row["method"] for row in summaries})
    aggregate = []
    for method in methods:
        rows = sorted((row for row in summaries if row["method"] == method), key=lambda row: int(row["draw_id"]))
        if len(rows) != 3:
            raise RuntimeError(f"Method {method} is missing a draw.")
        rates = np.asarray([float(row["success_rate"]) for row in rows])
        nf = np.asarray([float(row["nf_total_mean"]) for row in rows])
        nd = np.asarray([float(row["nd_mean"]) for row in rows])
        attempts = np.asarray([float(row["attempts_mean"]) for row in rows])
        counts = [int(row["success_count"]) for row in rows]
        ns = [int(row["n"]) for row in rows]
        aggregate.append({
            "method": method,
            "draw_success_counts": "|".join(map(str, counts)),
            "draw_n": "|".join(map(str, ns)),
            "observed_total_success": sum(counts),
            "observed_total_n": sum(ns),
            "observed_total_success_rate": sum(counts) / sum(ns),
            "mean_of_draw_success_rates": float(np.mean(rates)),
            "sd_of_draw_success_rates": float(np.std(rates, ddof=1)),
            "mean_of_draw_nf_means": float(np.mean(nf)),
            "sd_of_draw_nf_means": float(np.std(nf, ddof=1)),
            "mean_of_draw_nd_means": float(np.mean(nd)),
            "sd_of_draw_nd_means": float(np.std(nd, ddof=1)),
            "mean_of_draw_attempt_means": float(np.mean(attempts)),
            "uncertainty_unit": "three separately generated test draws; SD is across draw-level means",
            "pooled_binomial_independence_claimed": False,
        })
    write_csv(args.out / "aggregate_three_draws.csv", aggregate)

    selected = [row for row in aggregate if row["method"] in
                {"global_center_b10", "affine_raw_b10", "affine_rounded_b10"}]
    lines = [
        "# Affine shortcut three-draw summary",
        "",
        "| Method | Observed successes | Mean success (%) | Draw SD (pp) | Mean Nf | Nf draw SD | Mean Nd |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f'| {row["method"]} | {row["observed_total_success"]}/{row["observed_total_n"]} '
            f'| {100*float(row["mean_of_draw_success_rates"]):.4f} '
            f'| {100*float(row["sd_of_draw_success_rates"]):.4f} '
            f'| {float(row["mean_of_draw_nf_means"]):.4f} '
            f'| {float(row["sd_of_draw_nf_means"]):.4f} '
            f'| {float(row["mean_of_draw_nd_means"]):.4f} |'
        )
    lines += ["", "SD uses the three draw-level means. Repeated equations are not treated as extra training-seed replicates."]
    (args.out / "three_draw_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.out / "three_draw_summary.md")


if __name__ == "__main__":
    main()
