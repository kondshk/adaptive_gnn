# V6 author review draft

The editable manuscript is [STAR_GNN_BB_v6.tex](STAR_GNN_BB_v6.tex).
Compile the source with pdfLaTeX, then BibTeX, then pdfLaTeX twice.
Use the quantumarticle class and quantum bibliography style. The source
bundle consists of the main TeX file, references.bib, the four generated
`*_rows.tex` inputs and [eight vector PDFs](FIGURES_FOR_PAPER.md) under
`figures/`. Do not run the v5 insertion script on v6.

## Verification from the repository root

Use a disposable checkout for rebuilding files. The default command
checks the existing data, citations, selected inline rows and generated
LaTeX inputs. It does not retrain the models or regenerate test shots.

```sh
python -B analysis/v6/reproduce.py
python -B -m pytest -q
python -B analysis/v6/reproduce.py --blocks --figures --build
```

The follow-up environment was Windows, Python 3.13.5, NumPy 2.3.2,
SciPy 1.16.1, Torch 2.6.0+cu124 on CPU, torch-geometric 2.7.0,
ldpc 2.4.1, Stim 1.15.0, Matplotlib 3.10.5, pytest 9.0.2 and
MiKTeX 25.12 with quantumarticle 6.1. The historical Linux environment
is recorded in the repository lock. Differences in fonts and PDF
metadata can change file hashes. Compare rendered figures and data.
See [the v6 input digests](../../results/v6/inputs.sha256) for binary
data and checkpoints. Regenerate the four derived row files with
`python -B analysis/v6/tables.py --write`.

### Optional full replays

```sh
python -B analysis/v6/reproduce.py --r1
python -B analysis/v6/reproduce.py --r4
```

Replays write under `runs/v6` by default. Set `V6_RESULTS` to another
scratch directory for a fresh run. The R4 run uses 12 workers and
13.25 million pairs including the separate 3 million development pairs.
It can take tens of minutes. Its stored plan hashes describe the
original scripts. The current scripts resolve their data paths from the
repository and write new manifests. Validation compares paired arrays.
See [the original plan](../../results/v6/R4/common_p/plan.json) and
[the independent plan](../../results/v6/R4/confirm_288/plan.json).
Use a fresh scratch directory if changing script versions or platforms.

- R1 reuses the original BP-10-selected checkpoints for seeds 0–4.
  Rates 0.04 and 0.06 use test seeds 3001 and 3002. The 100-step
  follow-up changes only the flooding budget. A positive trace value
  counts unsatisfied checks, −1 means wrong logical class and zero
  means success for that component. Shot indices are zero-based.
  A block repair requires success in both components. The trajectory
  label uses plain BP on the Z component. Figure 4 uses a separate
  transfer sweep. The historical mechanism script reports Z only.
- R4 keeps 50,000 and 200,000 fresh pairs for the two smaller codes and
  10 million independent pairs for two-Gross. Use comparison.csv for
  Table 9(b). The first three million and the 13-million sensitivity
  analysis are separated in replication_and_pool.csv. No pilot or
  validation block contributes to a new count. The optional blocks
  check uses the original three-arm decoder on 10 selected blocks.
- Per-qubit fields use the error seed plus 7,777,777. The paired
  percentile bootstrap draws 100,000 joint outcome counts using seeds
  910000, 910001 and 920001 in code order. The cluster bootstrap uses
  seeds 6100–6103 for the four volatilities and 6200 for the 40 circuit
  profiles at p = 0.01. Decoder pairing is preserved in each draw.
  No bootstrap limit is inferred from the two all-zero cells.
- The drift estimators use seeds 1–5 and best epochs 21, 28, 26, 30
  and 21. Historical simulation commands for the baseline, drift and
  circuit runs are in reproduce_all.sh. That script rewrites v5 data
  and plots. Only run it in a separate disposable copy.

## Appendix A

The headline training remains in audit_headline_v2.py. The opt-in
`--two_correction` recipe in gnn_pipeline.train_unified uses online
code-capacity samples, split component priors, a shared five-feature
FiLM GNN, fixed-step neural BP and a posterior restart. Each GNN call
uses both check sets, the component LLR and the shot's p. The last
channel is zero initially and carries the intermediate variable
marginal on the second call. Stage two receives the posterior before
sigmoid saturation plus the new correction and starts with zero
messages. Neural iteration indices continue across this boundary.

For a code NPZ containing hx, hz, lx and lz, use the following template.

```sh
python -m gnn_pipeline.train_unified --mode code_capacity --online_regen --two_correction --code_npz PATH_TO_CODE.npz --p_range 0.01 0.10 --eta 20 --stage1_iters 10 --stage2_iters 10 --loss focal_syndrome --syn_weight 0.1 --out_dir runs/appendix
```

The older `--interleaved_train` flag retains the one-intervention path.
[Tests](../../tests/test_appendix.py) exercise training and validation
on the BB code. The gradient stress case uses a less biased, higher
rate batch to avoid saturation of all X marginals. The tiny training
run uses the proposed range and bias. Neither establishes performance.

## Before submission

Record the release commit, environment, runner and command logs.
Have someone independent of the script author run the verification
in a fresh environment and record differences. Verify repository
visibility and update the availability paragraph after publication.
Compare a preserved Overleaf build with the local PDF before filing
page references in the response.
