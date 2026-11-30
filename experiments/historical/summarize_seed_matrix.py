#!/usr/bin/env python3
"""Respect the two uncertainty units: training seed and generated test draw."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np


PATTERN = re.compile(r"^model_(?P<family>.+)_seed(?P<seed>\d+)$")


def read(path):
    with path.open(newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def stats(values, prefix):
    x=np.asarray(values,float)
    return {f"{prefix}_mean":float(x.mean()), f"{prefix}_sample_sd":float(x.std(ddof=1)) if len(x)>1 else np.nan, f"{prefix}_n":len(x)}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--run",type=Path,action="append",required=True); p.add_argument("--out-dir",type=Path,required=True); a=p.parse_args()
    rows=[]
    for draw,run in enumerate(a.run):
        for r in read(run/"method_summary.csv"):
            match=PATTERN.match(r["method"])
            if match:
                rows.append({**r,"draw_id":draw,"family":match["family"],"seed":int(match["seed"])})
    per_draw=[]
    for key in sorted({(r["family"],r["budget"],r["draw_id"]) for r in rows}):
        fam,budget,draw=key; g=[r for r in rows if (r["family"],r["budget"],r["draw_id"])==key]
        per_draw.append({"family":fam,"budget":budget,"draw_id":draw,**stats([r["success_rate"] for r in g],"success_across_training_seeds"),**stats([r["nf_total_mean"] for r in g],"nf_across_training_seeds")})
    per_seed=[]
    for key in sorted({(r["family"],r["budget"],r["seed"]) for r in rows}):
        fam,budget,seed=key; g=[r for r in rows if (r["family"],r["budget"],r["seed"])==key]
        per_seed.append({"family":fam,"budget":budget,"seed":seed,**stats([r["success_rate"] for r in g],"success_across_draws"),**stats([r["nf_total_mean"] for r in g],"nf_across_draws")})
    overall=[]
    for key in sorted({(r["family"],r["budget"]) for r in rows}):
        fam,budget=key; g=[r for r in per_seed if (r["family"],r["budget"])==key]
        overall.append({"family":fam,"budget":budget,**stats([r["success_across_draws_mean"] for r in g],"success_across_seed_draw_means"),**stats([r["nf_across_draws_mean"] for r in g],"nf_across_seed_draw_means"),"note":"each seed is one independent training replicate; draws are averaged within seed first"})
    write(a.out_dir/"per_draw_training_seed_variability.csv",per_draw)
    write(a.out_dir/"per_seed_draw_variability.csv",per_seed)
    write(a.out_dir/"overall_training_seed_variability.csv",overall)


if __name__=="__main__": main()
