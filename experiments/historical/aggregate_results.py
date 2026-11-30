#!/usr/bin/env python3
"""Aggregate independent draws and compute paired, per-template statistics."""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def bootstrap_delta(a: np.ndarray, b: np.ndarray, repeats: int, rng) -> tuple[float, float, float]:
    n = len(a); values = np.empty(repeats)
    delta = np.asarray(b, float) - np.asarray(a, float)
    for j in range(repeats):
        values[j] = np.mean(delta[rng.integers(0, n, n)])
    return float(delta.mean()), float(np.quantile(values, .025)), float(np.quantile(values, .975))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues); out = np.empty(len(pvalues)); running = 0.0; m = len(pvalues)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m-rank) * pvalues[idx])); out[idx] = running
    return out.tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, action="append", required=True, help="repeat for each independent test draw")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--compare", action="append", default=[], help="A,B pair; repeatable. Empty means all non-diagnostic pairs.")
    p.add_argument("--bootstrap-repeats", type=int, default=2000)
    p.add_argument("--paired-budget", type=int, default=10, help="Run costly paired inference only at this prespecified budget; 0 means all.")
    p.add_argument("--seed", type=int, default=7304021)
    args = p.parse_args()
    summaries = []
    prediction_maps = []
    for draw, run in enumerate(args.run):
        rows = read_csv(run / "method_summary.csv")
        for row in rows:
            row["draw_id"] = draw; summaries.append(row)
        mapping = {}
        for path in sorted((run / "predictions").glob("*_b*.npz")):
            stem, budget = path.stem.rsplit("_b", 1)
            mapping[(stem, int(budget))] = path
        prediction_maps.append(mapping)

    grouped = {}
    for r in summaries:
        grouped.setdefault((r["method"], int(r["budget"])), []).append(r)
    across = []
    for (method, budget), rows in sorted(grouped.items()):
        rates = np.asarray([float(r["success_rate"]) for r in rows])
        nf = np.asarray([float(r["nf_total_mean"]) for r in rows])
        nd = np.asarray([float(r["nd_mean"]) for r in rows])
        across.append({
            "method": method, "budget": budget, "draws": len(rows),
            "mean_success_rate": rates.mean(), "draw_sd_success_rate": rates.std(ddof=1) if len(rates)>1 else np.nan,
            "mean_nf": nf.mean(), "draw_sd_nf": nf.std(ddof=1) if len(nf)>1 else np.nan,
            "mean_nd": nd.mean(), "draw_sd_nd": nd.std(ddof=1) if len(nd)>1 else np.nan,
            "uncertainty_unit": "independently generated test draw",
        })
    write_csv(args.out_dir / "across_draw_summary.csv", across)

    pair_rows = []
    template_rows = []
    rng = np.random.default_rng(args.seed)
    for draw, mapping in enumerate(prediction_maps):
        available = sorted(mapping)
        if args.compare:
            pairs = []
            for value in args.compare:
                a, b = value.split(",", 1)
                for budget in sorted({k[1] for k in available}):
                    if args.paired_budget and budget != args.paired_budget:
                        continue
                    if (a, budget) in mapping and (b, budget) in mapping:
                        pairs.append(((a, budget), (b, budget)))
        else:
            ordinary = [k for k in available if not k[0].startswith("diagnostic_")]
            pairs = [(a, b) for a, b in itertools.combinations(ordinary, 2) if a[1] == b[1] and (not args.paired_budget or a[1] == args.paired_budget)]
        start_index = len(pair_rows)
        for (ma, budget), (mb, _) in pairs:
            with np.load(mapping[(ma, budget)], allow_pickle=False) as za, np.load(mapping[(mb, budget)], allow_pickle=False) as zb:
                a = {k: za[k] for k in za.files}; b = {k: zb[k] for k in zb.files}
            if not np.array_equal(a["equation_id"], b["equation_id"]):
                raise RuntimeError(f"ID mismatch: {ma}, {mb}, draw {draw}")
            sa, sb = np.asarray(a["success"], bool), np.asarray(b["success"], bool)
            a_only, b_only = int(np.sum(sa & ~sb)), int(np.sum(~sa & sb))
            discordant = a_only + b_only
            pvalue = float(binomtest(min(a_only,b_only), discordant, .5).pvalue) if discordant else 1.0
            sd = bootstrap_delta(sa, sb, args.bootstrap_repeats, rng)
            nd = bootstrap_delta(a["nf_total_accounted"], b["nf_total_accounted"], args.bootstrap_repeats, rng)
            pair_rows.append({
                "draw_id": draw, "budget": budget, "method_A": ma, "method_B": mb, "direction": "B_minus_A",
                "n": len(sa), "A_only_success": a_only, "B_only_success": b_only,
                "mcnemar_exact_p": pvalue, "success_delta": sd[0], "success_ci95_low": sd[1], "success_ci95_high": sd[2],
                "nf_delta": nd[0], "nf_ci95_low": nd[1], "nf_ci95_high": nd[2],
            })
            for template in np.unique(a["template_id"]):
                keep = np.asarray(a["template_id"]) == template
                template_rows.append({
                    "draw_id": draw, "budget": budget, "method_A": ma, "method_B": mb,
                    "template_id": int(template), "n": int(keep.sum()),
                    "A_success_rate": float(sa[keep].mean()), "B_success_rate": float(sb[keep].mean()),
                    "B_minus_A_success": float(sb[keep].mean()-sa[keep].mean()),
                    "B_minus_A_nf": float(np.mean(b["nf_total_accounted"][keep]-a["nf_total_accounted"][keep])),
                })
        adjusted = holm([r["mcnemar_exact_p"] for r in pair_rows[start_index:]])
        for row, value in zip(pair_rows[start_index:], adjusted):
            row["mcnemar_holm_within_draw"] = value
    write_csv(args.out_dir / "paired_comparisons.csv", pair_rows)
    write_csv(args.out_dir / "per_template_paired.csv", template_rows)


if __name__ == "__main__":
    main()
