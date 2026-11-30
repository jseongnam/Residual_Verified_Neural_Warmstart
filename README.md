# Residual-Verified Neural Warm Starts for Scalar Root Finding

Research code for **Residual-Verified Global Neural Warm Starts for Evaluation-Efficient Scalar Root Finding**, by Seokjun Jeong and Yoosoo Oh, accepted for publication in *IEEE Access* (2026).

[Paper (DOI)](https://doi.org/10.1109/ACCESS.2026.3756405) · [Seokjun Jeong on GitHub](https://github.com/jseongnam)

## How the solver works

[![RV-GC solver framework showing neural initialization, safeguarded Newton refinement, and residual verification](docs/figures/framework.png)](docs/figures/framework.pdf)

The goal is to find a real root of a scalar nonlinear equation within a supplied interval while limiting the number of function evaluations. The RV–GC solver has three steps.

1. A neural initializer reads the symbolic equation and its numerical parameters and proposes a starting center. This step requires no evaluations of the target function.
2. Safeguarded Newton iterations refine the proposal. If the first attempt fails, the solver tries an ordered sequence of nearby seeds, with the interval midpoint as the final rescue seed.
3. The solver independently evaluates the operational function at the returned candidate. It accepts a finite, in-domain candidate when the absolute residual is at most `1e-10`.

The reported function count includes unsuccessful attempts and the final verification call. Derivative requests are tracked separately.

## Quick start

Use Python 3.10 and run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python run.py check
python run.py compare --smoke --models all --device cpu --out runs/smoke
```

`check` runs the structural and affine-baseline checks. The CPU smoke run generates a small dataset and exercises training and evaluation for all five architectures. Use it to verify your installation before starting a full experiment.

## Run the model comparison

With a CUDA-enabled PyTorch installation:

```bash
python run.py compare --models all --device cuda --out runs/independent
```

The default comparison trains an MLP, GRU, LSTM, hybrid model, and Transformer on the independent affine-proposal distribution. It uses three training seeds per architecture and compares the learned centers with midpoint, raw affine, and rounded affine initialization under the same numerical solver.

To evaluate an existing checkpoint on compatible test shards:

```bash
python run.py evaluate --data-dir /path/to/draw_0_program --checkpoint /path/to/best.pt --device cuda --out-dir runs/frozen_eval
```

## Interpreting the paper results

The paper reports different comparisons on two equation distributions. The initialization method with the lowest query cost depends on how the equations were generated.

| Experiment | Reported result |
|---|---|
| Root-conditioned R48, three fresh draws | Rounded affine initialization solved 30,000/30,000 equations at 8.6625 mean function evaluations. The frozen Transformer solved 29,995/30,000 at 8.9885. |
| Independent affine proposals, historical five-seed study | Learned initialization reduced mean function evaluations from 17.1107 for rounded affine to 14.2385, a 16.79% reduction in this comparison. |
| Independent affine proposals, separate three-seed architecture study | The GRU used 82,931 parameters and averaged 13.1261 function evaluations. The comparison Transformer used 2,038,243 parameters and averaged 13.5059. |

The `compare` command runs the three-seed architecture study. The historical five-seed workflow has its own configuration under `experiments/historical/`. Replaying the frozen-model results requires the corresponding original checkpoints and evaluation draws. This repository includes the code and generators. Full trained checkpoints and datasets are excluded.

## Repository layout

| Path | Contents |
|---|---|
| `run.py` | Entry point for experiments and checks |
| `experiments/models/` | Data generation, model training, matched evaluation, and reporting |
| `experiments/historical/` | Five-seed experiments, affine controls, and input ablations |
| `experiments/audits/` | Classical baselines, precision checks, timing, and root audits |

Run `python run.py --help` to list the workflows or `python run.py compare --help` to see model-comparison options. Before running the historical workflow, update the original server paths in a copy of `experiments/historical/configs/paper.json`.

## Citation

Seokjun Jeong and Yoosoo Oh, “Residual-Verified Global Neural Warm Starts for Evaluation-Efficient Scalar Root Finding,” *IEEE Access*, 2026. [doi:10.1109/ACCESS.2026.3756405](https://doi.org/10.1109/ACCESS.2026.3756405)
