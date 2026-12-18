# Phase A reproduction

This is an exploratory architecture comparison. All learned configurations use training seed 0. Run commands from the v7 root in a clean local copy with the environment in results/v7/phase_bc/hardware.json. Training directories are preserved and the trainer refuses to overwrite them. The archived results are in results/v7/phase_a. Validation data must stay separate from later test draws.

## Protocol

The two training streams each contain 4,000 shots with sinusoidal drift around 0.02 and 0.03. The 4,000 validation shots have nominal rate 0.04 and bias 20. The two physical components are independently sampled. Their separate decoders use the same nominal starting LLR, as in the primary experiment. All configurations decode X and Z and are scored on block failures. A hard decision must satisfy every check and have zero logical residual on both components.

The network has three typed message-passing layers and 32 hidden features. AdamW uses learning rate 0.002 and weight decay 0.0001, with batch size 64 and gradient norm clipping at 1.0. The same seeded permutation stream controls all arms. Each run lasts 20 epochs and selects the earliest minimum in validation block failures after 10 fixed flooding min-sum iterations with scale 0.8. The single-seed controlled rerun uses deterministic CUDA and its own shuffle generator. The earlier paper's CPU-trained checkpoints and 20,000 held-out shots are a separate experiment.

| Arm | Supervision | Learned adjustment | Graph |
|---|---|---|---|
| A0 | Pre-BP focal on Z | Shared across Z and X | Full |
| A1 | Pre-BP focal on Z | Z only | Full |
| A2 | Post-BP focal on Z | Z only | Full |
| A3 | Post-BP soft syndrome and logical parity loss on Z | Z only | Full |
| A4 | Best objective among A1–A3 | Z only | Data and X checks |
| A5 | Sum of post-BP X and Z focal losses | Two separate outputs | Full |

A0 replays the exact A1 sequence of twenty model states with the adjustment applied to both components. Only validation routing changes, so gradient steps are identical. Both arms select their own epoch. A4 uses the best full-graph Z objective with ties broken in A1, A2, A3 order. It retains the common weights at initialization, removes Z-check nodes and their edge networks, and leaves the X-component BP branch intact. A5 starts with two identical output rows and can learn distinct values. Its X weight gradients are counted before clipping. The auxiliary X training objective from the pilot is outside this comparison.

The coset surrogate compares parity probabilities computed from soft marginals with the syndrome and true logical parities. It assumes independent marginals and is an approximation to decoding success. It preserves the target under stabilizer multiplication. Exact block LER is measured separately.

## Reproduction sequence

```powershell
python -B analysis/v7/check_phase_a.py
python -B analysis/v7/train.py --device cuda --seed 0 --full pre_z
python -B analysis/v7/phase_a.py shared
python -B analysis/v7/train.py --device cuda --seed 0 --full post_z
python -B analysis/v7/train.py --device cuda --seed 0 --full coset_z
python -B analysis/v7/phase_a.py tail
python -B analysis/v7/phase_a.py report
```

To verify the archived weights on the recorded CUDA environment without training again, run `python -B analysis/v7/phase_a.py audit`. This checks the hashes, repeats inference and compares all validation outcomes and 42 directed comparisons with the stored masks.

The last command re-evaluates selected weights and checks every result against its logged minimum. It checks equality of all plain X outcomes for Z-only arms, all pairwise accounting identities, and two ways of scoring failures. Output files include model weights, SHA-256 hashes, selection metadata, per-epoch histories, per-shot masks, current loss values on the selected weights and paired outcomes. The original input arrays remain in data/headline_v2. Use protocol.json and scores.csv to identify them and the model files.

## Interpretation

Only the validation set determined the winning epoch and the secondary graph's objective. Differences on the same set are optimistic estimates of performance. Training seeds would measure training variability. Fresh paired shots would measure uncertainty on unseen draws. Conditions at other bias ratios, across codes, or at matched wall time require separate experiments.

Use the win and loss columns in paired.csv together. An arm wins when it succeeds and its reference fails. The two reported LERs can coincide even when the sets differ. Compare the same diagnostic loss across arms. The magnitudes of focal and parity losses have different scales. Epoch times in history.csv include validation and may overlap other development tasks. A0 times cover only checkpoint replay. These times are unsuitable for decoder latency claims.

## Observations from seed 0

Plain BP had 454 validation failures. A0 and A1 each chose epoch 8, with 397 and 398 failures. Their difference was one X failure that A0 repaired. A4 selected pre-BP focal loss based on A1 and reached 399 failures at epoch 7. It exchanged 18 wins and 19 losses with A1. Its GNN uses 29,921 parameters and 216 undirected edges, down from 39,329 and 432. Both classical BP branches still run. Runtime and equivalence remain untested.

A2, A3 and A5 selected epoch 1 with 453, 454 and 454 failures. A3 and A5 produced the same block failure masks as plain BP. In A5 the X output weight gradient was zero on all 2,500 minibatches. The shared network can still change X predictions. No general conclusion on end-to-end training follows from these common hyperparameters.

The validation post-BP Z focal loss fell from 0.01847 for BP to 0.00770 for A2. The post-BP parity loss fell from 0.19422 for BP to 0.17019 for A3. Yet the mean within-shot range of adjusted Z LLRs was 0.00106 and 0.00425 for A2 and A3, compared with 4.25 for A1. Nearly uniform positive rescaling can change confidence while preserving min-sum hard decisions. The exact theorem in v6 assumes unclipped messages.

Run `python -B analysis/v7/phase_a_mean.py` for the exploratory control in mean_control.csv. It holds each model's X outcomes fixed and replaces all adjusted Z LLRs by that shot's mean. The Z failure mask then matched plain BP for every arm on all 4,000 shots. A1 lost 69 repairs and avoided 13 new failures. A2 and A3 retained almost the same soft losses after averaging. This links the measured Z gain to variation across qubits for these checkpoints. It does not establish a general mechanism or validation-independent effect.
