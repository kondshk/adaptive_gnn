# GNN-Assisted Belief Propagation for Bivariate Bicycle Codes

Jothiradithya Sai Konduru, Anish Chedalla and Nithin Raveendran

[Read the paper](output/pdf/STAR_GNN_BB_v7_transfer.pdf) · [Overleaf ZIP](output/pdf/STAR_GNN_BB_v7_transfer.zip) · [LaTeX source](paper/v7/transfer/main.tex) · [Reproduction guide](analysis/v7/README.md) · [Earlier versions](paper/README.md)

A graph neural network learns a starting reliability for each qubit from the syndrome. Flooding belief propagation (BP) then decodes both error components. We trained on [[72,12,6]] and used the same networks on two larger bivariate bicycle codes without retraining.

## How much does the learned prior help?

The seven-layer GNN lowered block logical error rate (LER) at ten fixed BP iterations on all three codes. Each row uses 20,000 paired shots at nominal error rate 0.04 and Z bias 20. GNN results average five independent training seeds.

| Code | BP-10 LER | GNN-BP-10 LER | Relative reduction |
|---|---:|---:|---:|
| [[72,12,6]] | 10.530% | 8.285% | 21.3% |
| Gross [[144,12,12]] | 7.370% | 3.773% | 48.8% |
| two-Gross [[288,12,18]] | 9.990% | 3.790% | 62.1% |

Serial BP with ordered-statistics decoding (BP-OSD) gave lower error rates. The two-Gross BP-OSD estimate is preliminary with five failures. The three codes differ in length, encoding rate and distance.

## Can the prior save decoding time?

Direct evaluation of the seven-layer GNN added substantial cost. We tabulated a separate three-layer network using 30,856 entries per nominal rate and checkpoint. With first-match stopping, the table and six BP iterations at most improved accuracy over BP capped at ten and cut median CPU time by **7.7–19.4% per batch of 64**. Single-shot gains were inconsistent. These measurements exclude setup and use an Intel Core Ultra 9 185H.

![Paired block errors and time per batch for both deployments](results/v7/replication/comparison.png)

See [the full study](analysis/v7/REPLICATION.md) for paired intervals, failure types, the local frequency control and hardware details.

## Check the results

From the repository root in a fresh Python environment, run the following for a read-only check. It needs no GPU or trained-model execution.

```sh
python -m pip install numpy==2.3.2
python -B analysis/v7/verify_release.py
```

The [reproduction guide](analysis/v7/README.md) covers the manuscript build, tests, full GPU replay and timing. The [search protocol](analysis/v7/OPTUNA.md) explains how the two models were selected. [Stored outcomes](results/v7/replication) include the raw per-shot flags and timing logs.

## Repository map

| Directory | Contents |
|---|---|
| [paper](paper) and [output/pdf](output/pdf) | Manuscript sources, earlier versions and current publication files |
| [analysis/v7](analysis/v7) | Training, native inference, model selection, statistical checks and figures |
| [analysis/v6](analysis/v6) | Earlier model, failure trajectories and calibration studies |
| [gnn_pipeline](gnn_pipeline), [codes](codes), [astra_stim](astra_stim) | Graph models, BP, code construction and circuit simulation |
| [data](data) and [results](results) | Inputs, model weights, validation grids and per-shot results |
| [tests](tests) | CPU tests of the codes, decoders, loss functions, circuit and proposed variants |

The root audit scripts, `make_tables.py`, `reproduce_all.sh` and `requirements-lock.txt` belong to the [original v5 workflow](https://github.com/kondshk/adaptive_gnn/tree/e0396c4dd794c89b9493cea9e2805ba5c4a7823f). The v7 guide identifies the scripts needed for each figure and table.

## Acknowledgments

We thank the University of Arizona STAR Lab and QEC Labs for their guidance and support. An earlier version was presented as a poster at QEC 2026 in Santa Barbara, sponsored by Google Quantum AI.
