# Reproducing the v7 results

Run commands from the repository root. The archived inputs and weights are included. The first two sections work without model training, CUDA or Optuna.

## Check the evidence

In a fresh Python environment, install NumPy and run the verifier.

```sh
python -m pip install numpy==2.3.2
python -B analysis/v7/verify_release.py
```

The verifier checks 47 search checkpoints and eight additional training runs by SHA-256. It repeats selection from the validation grids, checks per-shot outcomes, recomputes the paired bootstrap comparisons and latency quantiles, and checks the headline numbers and appendix rows in the manuscript. It reads the archived results without loading trained networks. The recorded bootstrap intervals use NumPy 2.3.2. Other random number generator versions can change exact quantiles.

## Rebuild the figures and paper

```sh
python -m pip install matplotlib==3.10.5
python -B analysis/v7/transfer_figures.py
python -B analysis/v7/build_transfer.py
```

The first script draws Figures 1–3 from the archived outcomes and writes Table 16. The second creates [the Overleaf ZIP](../../output/pdf/STAR_GNN_BB_v7_transfer.zip), verifies its contents, extracts it into a temporary directory and builds [the PDF](../../output/pdf/STAR_GNN_BB_v7_transfer.pdf). It requires pdfLaTeX, BibTeX and LaTeX packages including revtex, algorithm2e and siunitx. The class and bibliography style ship with the source. For Overleaf, upload the ZIP and use `main.tex` with pdfLaTeX. Differences in TeX distributions, fonts or PDF metadata can affect rendering and file hashes.

## Replay the models

Use a CUDA build of PyTorch, a C++ compiler named `g++` on PATH and the project dependencies. The original setup is recorded in [hardware.json](../../results/v7/replication/72_12_6/hardware.json) and [the environment notes](../../requirements-v7.txt). Install the CUDA build for your system first. In a fresh environment with Python 3.13, the reference Windows installation used Torch 2.6.0+cu124. The other pinned dependencies are installed by the first command below.

```sh
python -m pip install -r requirements-v7.txt
python -m pip install -e ".[dev]"
python -B -m pytest -q
python -B analysis/v6/reproduce.py
python -B analysis/v7/replication_engine.py
```

The engine test compares native hard decisions and stopping counts with the PyTorch reference on all three codes. The trained model replay uses the ten archived networks. For a fresh output folder in PowerShell, run the following commands. On Linux set the variable with `export BB_REPLAY_DIR=runs/v7/replay`. Leave `BB_STUDY_DIR` unset to use the archived models.

```powershell
$env:BB_REPLAY_DIR = 'runs/v7/replay'
python -B analysis/v7/replication_eval.py
python -B analysis/v7/replication_stats.py
python -B analysis/v7/mechanism_transfer.py
python -B analysis/v7/verify_release.py --replay runs/v7/replay
```

This generates the three 20,000-shot samples and compares every failure mask and iteration count to the archive. Report the software and device if a hard decision differs. Floating-point operations close to zero can change a decision. Timing is a separate experiment. Follow [REPLICATION.md](REPLICATION.md) for the timing, direct inference, component-prior and empirical controls. Use the same replay folder for those scripts. Close competing workloads before timing.

## Evidence map

| Location in v7 | Code and data |
|---|---|
| Model selection and Figure 2a | [Optuna protocol](OPTUNA.md), [validation grids and trained networks](../../results/v7/optuna_v1), [rate sweep](../../results/v7/optuna_v1/confirm) |
| Figure 2b and Table 3 | [Fixed-budget evaluation](replication_eval.py), [summary and paired intervals](replication_stats.py), [three-code archive](../../results/v7/replication) |
| Figure 3 and Tables 4, 16–17 | [CPU timing](replication_timing.py), [direct GPU timing](replication_direct.py), [empirical comparison](replication_control.py), [failure breakdown](mechanism_transfer.py) |
| Figure 4 | [Original model rate sweep](PHASE_BC.md), [data](../../results/v7/phase_bc), [plot](figures_bc.py) |
| Figures 5–9 and Tables 5–15 | [Original studies and generation instructions](../../paper/v6/README.md), [v6 checks](../v6/reproduce.py), [earlier results](../../results) |
| Figures 10–12 and Appendix A | [LaTeX diagrams](../v6/diagrams), [opt-in implementation](../../gnn_pipeline/train_unified.py), [tests](../../tests/test_appendix.py) |

The historical notes [PHASE_A.md](PHASE_A.md) and [PHASE_BC.md](PHASE_BC.md) describe earlier experiments. The original shared correction, three-layer table and seven-layer model are distinct. Only the three-layer table supports the reported batch speedup. Use [OPTUNA.md](OPTUNA.md) to run a separate adaptive search. The archived weights are sufficient for every command above.
