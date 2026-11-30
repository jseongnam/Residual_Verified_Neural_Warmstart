#!/usr/bin/env python3
"""Resumable one-command orchestrator for the complete affine-leakage study."""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def command(log: Path, argv: list[str], marker: Path | None = None, dry=False):
    print("+", " ".join(argv), flush=True)
    if dry: return
    if marker is not None and marker.exists():
        print("  [resume] already complete:", marker, flush=True); return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n[{time.strftime('%F %T')}] {' '.join(argv)}\n"); f.flush()
        subprocess.run(argv, check=True, stdout=f, stderr=subprocess.STDOUT)
    if marker is not None and not marker.exists():
        raise RuntimeError(f"command ended but completion marker is missing: {marker}")


def generator_cmd(py, cfg, out, seed, per_shard, overwrite=False):
    x=cfg["independent_affine"]
    argv=[py,str(HERE/"core_sources/generate_realworld_equation_testset.py"),"--out-dir",str(out),"--workers",str(x["workers"]),"--num-shards",str(x["num_shards"]),"--per-shard",str(per_shard),"--seed",str(seed),"--max-abs-root",str(x["max_abs_root"]),"--independent-b-max",str(x["independent_b_max"])]
    if x.get("compressed"): argv.append("--compressed")
    if overwrite: argv.append("--overwrite")
    return argv


def training_cmd(py,cfg,data,out,seed,mask):
    t=cfg["training"]
    argv=[py,str(HERE/"core_sources/train_global_interval_program.py"),"--data-dir",str(data),"--out-dir",str(out),"--model",t["model"],"--top-k",str(t["top_k"]),"--d-model",str(t["d_model"]),"--batch-size",str(t["batch_size"]),"--num-workers",str(t["num_workers"]),"--epochs",str(t["epochs"]),"--patience",str(t["patience"]),"--lr",str(t["lr"]),"--weight-decay",str(t["weight_decay"]),"--seed",str(seed),"--run-test"]
    if mask: argv.append("--mask-affine")
    return argv


def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=HERE/"configs/paper.json"); p.add_argument("--smoke",action="store_true"); p.add_argument("--dry-run",action="store_true"); p.add_argument("--skip-training",action="store_true"); p.add_argument("--skip-current-replay",action="store_true"); a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding="utf-8")); py=cfg.get("python",sys.executable); root=Path(cfg["paths"]["output_root"]).expanduser().resolve()
    seeds=list(cfg["training_seeds"]); ia=cfg["independent_affine"]; evcfg=cfg["evaluation"]
    train_per=int(ia["train_per_shard"]); test_per=int(ia["test_per_shard"]); max_samples=int(evcfg["max_samples"])
    if a.smoke:
        seeds=seeds[:1]; train_per=64; test_per=32; max_samples=64
        cfg["training"].update({"epochs":1,"patience":1,"batch_size":64,"num_workers":0}); cfg["independent_affine"]["workers"]=2
    if not a.dry_run:
        root.mkdir(parents=True,exist_ok=True)
        (root/"resolved_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")

    raw_train=root/"data/independent_train_raw"; prog_train=root/"data/independent_train_program"
    command(root/"logs/generate_train.log",generator_cmd(py,cfg,raw_train,ia["train_seed"],train_per),raw_train/"manifest.json",a.dry_run)
    command(root/"logs/convert_train.log",[py,str(HERE/"convert_to_program_shards.py"),"--input-dir",str(raw_train),"--output-dir",str(prog_train)],prog_train/"conversion_manifest.json",a.dry_run)
    gauge=cfg["gauge_randomization"]; gauge_train=root/"data/gauge_train_program"
    command(root/"logs/gauge_train.log",[py,str(HERE/"gauge_randomize_program_shards.py"),"--input-dir",str(prog_train),"--output-dir",str(gauge_train),"--seed",str(gauge["seed"]),"--q-max",str(gauge["q_max"])],gauge_train/"gauge_manifest.json",a.dry_run)
    draw_dirs=[]; gauge_draw_dirs=[]
    for draw,seed in enumerate(ia["test_draw_seeds"]):
        raw=root/f"data/draw_{draw}_raw"; prog=root/f"data/draw_{draw}_program"; draw_dirs.append(prog)
        command(root/f"logs/generate_draw_{draw}.log",generator_cmd(py,cfg,raw,seed,test_per),raw/"manifest.json",a.dry_run)
        command(root/f"logs/convert_draw_{draw}.log",[py,str(HERE/"convert_to_program_shards.py"),"--input-dir",str(raw),"--output-dir",str(prog)],prog/"conversion_manifest.json",a.dry_run)
        gauge_prog=root/f"data/draw_{draw}_gauge_program"; gauge_draw_dirs.append(gauge_prog)
        command(root/f"logs/gauge_draw_{draw}.log",[py,str(HERE/"gauge_randomize_program_shards.py"),"--input-dir",str(prog),"--output-dir",str(gauge_prog),"--seed",str(gauge["seed"]+draw+1),"--q-max",str(gauge["q_max"])],gauge_prog/"gauge_manifest.json",a.dry_run)

    if not a.skip_training:
        all_groups={
            "current_noaffine":(Path(cfg["paths"]["current_train_data"]),True),
            "independent_full":(prog_train,False),
            "independent_noaffine":(prog_train,True),
            "gauge_full":(gauge_train,False),
            "gauge_noaffine":(gauge_train,True),
        }
        groups=[(name,*all_groups[name]) for name in cfg.get("training_groups",all_groups)]
        for name,data,mask in groups:
            for seed in seeds:
                out=root/"training"/name
                run=out/f"global_interval_program_{cfg['training']['model']}_k{cfg['training']['top_k']}_seed{seed}"
                command(root/f"logs/train_{name}_seed{seed}.log",training_cmd(py,cfg,data,out,seed,mask),run/"best.pt",a.dry_run)

    checkpoints=[]
    for pattern in cfg.get("existing_full_checkpoint_globs",[]):
        for i,path in enumerate(sorted(glob.glob(pattern))):
            seed=Path(path).parent.name.replace("seed_","")
            checkpoints.append((f"current_full_seed{seed or i}",Path(path)))
    for name in cfg.get("training_groups",[]):
        for seed in seeds:
            path=root/"training"/name/f"global_interval_program_{cfg['training']['model']}_k{cfg['training']['top_k']}_seed{seed}"/"best.pt"
            if a.dry_run or path.exists(): checkpoints.append((f"{name}_seed{seed}",path))
    if not checkpoints and not a.dry_run: raise RuntimeError("No checkpoints found; train first or fix checkpoint globs")

    for condition,condition_draws in (("independent",draw_dirs),("gauge",gauge_draw_dirs)):
        matched_runs=[]
        for draw,data in enumerate(condition_draws):
            out=root/f"evaluation/{condition}/draw_{draw}"; matched_runs.append(out)
            argv=[py,str(HERE/"run_matched_dataset.py"),"--data-dir",str(data),"--out-dir",str(out),"--budgets",",".join(map(str,evcfg["budgets"])),"--max-samples",str(max_samples),"--device",evcfg["device"],"--interval-batch-size",str(evcfg["interval_batch_size"]),"--tol",str(evcfg["tol"]),"--maxiter",str(evcfg["maxiter"])]
            if evcfg.get("permute_affine"): argv.append("--permute-affine")
            for label,path in checkpoints: argv += ["--checkpoint",f"{label}={path}"]
            command(root/f"logs/evaluate_{condition}_draw_{draw}.log",argv,out/"method_summary.csv",a.dry_run)
            if condition=="independent" and evcfg.get("run_classical"):
                cout=root/f"classical/draw_{draw}"
                command(root/f"logs/classical_draw_{draw}.log",[py,str(HERE/"core_sources/benchmark_classical_root_baselines.py"),"--data-dir",str(data),"--evaluator-code",str(HERE/"core_sources/evaluate_program_global_local_pipeline.py"),"--out-dir",str(cout),"--methods",evcfg["classical_methods"],"--grid-points",str(evcfg["classical_grid_points"]),"--max-samples",str(max_samples),"--residual-tol",str(evcfg["tol"])],cout/"baseline_comparison.csv",a.dry_run)
        report=root/f"reports/{condition}"
        agg=[py,str(HERE/"aggregate_results.py"),"--out-dir",str(report),"--bootstrap-repeats",str(evcfg["bootstrap_repeats"]),"--paired-budget","10"]
        for label,_ in checkpoints: agg += ["--compare",f"affine_rounded,model_{label}"]
        seedagg=[py,str(HERE/"summarize_seed_matrix.py"),"--out-dir",str(report)]
        for run in matched_runs: agg += ["--run",str(run)]; seedagg += ["--run",str(run)]
        command(root/f"logs/aggregate_{condition}.log",agg,report/"across_draw_summary.csv",a.dry_run)
        command(root/f"logs/seed_aggregate_{condition}.log",seedagg,report/"overall_training_seed_variability.csv",a.dry_run)

    if cfg.get("run_current_stage2_affine_replay") and not (a.skip_current_replay or a.smoke):
        current=[]
        for draw in range(3):
            out=root/f"current_stage2_affine/draw_{draw}"; current.append(out)
            command(root/f"logs/current_affine_draw_{draw}.log",[py,str(HERE/"affine_current/run_affine_baseline.py"),"--mode","full","--project",cfg["paths"]["project_root"],"--stage2-root",cfg["paths"]["stage2_root"],"--draw",str(draw),"--out",str(out)],out/"summary_by_method.csv",a.dry_run)
        aggregate_argv=[py,str(HERE/"affine_current/aggregate_affine_draws.py"),"--out",str(root/"current_stage2_affine/aggregate")]
        for item in current: aggregate_argv += ["--draw-dir",str(item)]
        command(root/"logs/current_affine_aggregate.log",aggregate_argv,root/"current_stage2_affine/aggregate/aggregate_three_draws.csv",a.dry_run)
    print("DONE:",root)


if __name__=="__main__": main()
