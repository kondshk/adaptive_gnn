# Five-seed replication and transfer of learned priors

## What changed

We kept both configurations and correction multipliers from [the validation search](OPTUNA.md) fixed. We extended training seeds 0–2 to 0–4 and evaluated them on fresh paired shots. Every model trained on [[72,12,6]]. No training or calibration used either larger code. The two larger codes have the same local degrees, so this tests transfer within one family at one noise setting. It cannot isolate the effect of distance.

The seven-layer model yields the lowest block error of the two neural candidates at ten iterations. The three-layer model can run as a small lookup followed by up to six BP iterations. These are distinct deployments. [Matplotlib overview](../../results/v7/replication/comparison.png)

## Fixed flooding budgets

All entries except the last column are block LER in percent. The last column gives absolute improvement of the seven-layer model over BP-10 in percentage points with a paired 95% interval.

| Code | BP-10 | GNN-BP-10 | BP-100 | GNN-BP-100 | Serial BP-OSD | Ten-step gain |
|---|---:|---:|---:|---:|---:|---:|
| [[72,12,6]] | 10.530 | 8.285 | 8.255 | 7.455 | 6.615 | 2.245 [2.042, 2.451] |
| [[144,12,12]] | 7.370 | 3.773 | 2.285 | 2.415 | 0.535 | 3.597 [3.333, 3.864] |
| [[288,12,18]] | 9.990 | 3.790 | 1.185 | 0.875 | 0.025* | 6.200 [5.857, 6.544] |

*Five serial BP-OSD failures on two-Gross. This estimate is preliminary under the 100-event criterion. Serial min-sum BP-OSD uses a 100-iteration cap, scaling 0.8, combination sweep order 10 and its own stopping rule. It has the lowest observed error on all three codes.

All five seeds improved on BP-10 on each code. Relative reductions of the mean were 21.32%, 48.81% and 62.06%. The sample SD across training seeds was 0.117, 0.134 and 0.264 percentage points for GNN-BP-10. At 100 iterations the Gross difference of −0.130 points [−0.317, 0.055] is inconclusive. At its validation-selected cap of 15, the seven-layer model scored 8.133%, 3.287% and 3.078%. Its advantage over BP-100 on [[72,12,6]] was 0.122 points [−0.079, 0.327]. On the other two codes BP-100 clearly did better than GNN-BP-15.

The failure types matter. On [[72,12,6]], BP-10 had 8.705% syndrome mismatches and 1.825% syndrome matches with a logical error. The seven-layer model had 2.958% and 5.327%, respectively. It repaired an average 494 of 2,106 failures and introduced 45 failures. Another 720.6 shots on average changed from a mismatch to a matching syndrome with a logical error. Those remain failures. On Gross at 100 iterations, mismatches fell from 2.140% to 2.036% while matching syndromes with logical errors rose from 0.145% to 0.379%. These are changes in outcomes, not proof of a particular learned algorithm.

## First-match stopping and deployment

A component stops at its first syndrome match or the cap. We use the same rule for both columns. Times are median seconds per 64-shot batch on the Intel Core Ultra 9 185H, including the local lookup where applicable. The GNN here is the three-layer model.

| Code | BP-10 LER | GNN-BP-6 LER | Gain in points [95%] | BP-10 s | GNN-BP-6 s | Time saved |
|---|---:|---:|---:|---:|---:|---:|
| [[72,12,6]] | 10.465% | 9.646% | 0.819 [0.656, 0.984] | 0.0002542 | 0.0002346 | 7.7% |
| [[144,12,12]] | 7.205% | 6.100% | 1.105 [0.862, 1.344] | 0.0005562 | 0.0004650 | 16.4% |
| [[288,12,18]] | 9.810% | 8.137% | 1.673 [1.343, 2.003] | 0.0014234 | 0.0011467 | 19.4% |

All five per-seed batch medians improved on BP-10 on each code. Mean Z steps fell from 2.677 to 1.432, 3.416 to 1.758 and 4.413 to 2.226. Primary single-shot medians in seconds were 0.0000311 vs 0.0000332, 0.0000346 vs 0.0000368 and 0.0000456 vs 0.0000456, respectively. There is no consistent single-shot advantage. The table takes roughly 0.02 s to build per model and nominal rate. Plain BP at six steps also costs less than BP-10, but its first-match LER was 13.175%, 12.885% and 17.530%. These are measured comparisons at specified budgets, without a claim of globally optimal speed.

The seven-layer direct implementation used the RTX 4060 Laptop GPU for graph inference and CPU BP. For 64 shots at ten fixed BP steps, the respective BP and GNN-BP medians in a separate paired run were 0.0005481 vs 0.0080686, 0.0013409 vs 0.0110813 and 0.0030203 vs 0.0110538 s. This includes host transfers with a resident model and prebuilt graph. Even the separate [[72,12,6]] deep cache at 15 steps took 0.0027232 s per batch with first-match stopping, versus 0.0002936 s for BP-15. Its 153,691 keys covered 18,990 of 20,000 shots and required about 16 s of setup. Its fallback on cache misses matters. We have no evidence of a seven-layer wall-time advantage at these settings.

## Controls and interpretation

- The empirical rule uses the three-layer neighborhood, the same training examples, pooled conditional log odds with one pseudo-observation, and a fixed multiplier of 0.75. At ten fixed steps its LER was 8.705%, 4.825% and 5.165%. The seven-layer mean improved on it by 0.420 [0.233, 0.606], 1.052 [0.850, 1.257] and 1.375 [1.119, 1.627] percentage points. The deeper network can use more distant checks.
- An exploratory control at six steps reuses this empirical rule without retuning. With first-match stopping the empirical LER was 9.305%, 6.565% and 8.190%. The three-layer GNN advantage was −0.341 [−0.520, −0.162], 0.465 [0.238, 0.689] and 0.053 [−0.236, 0.343] points. The two rules had similar time in a separate randomized replay. This limits the claim that neural training alone explains the batch gain.
- Standard flooding uses the nominal p for both priors, following the earlier paper. A post hoc sensitivity check with component-specific priors for plain BP changed zero ten-step failure flags under either stopping rule. Fixed 100-step counts changed from 1,651 to 1,662, 457 to 463 and 237 to 242. Serial BP-OSD uses the component-specific priors throughout.
- These tests are separate from the original five-model 12.55% result, the earlier three-seed evaluation and the oracle study. No test shots were pooled. No claim of independent human reproduction is implied.

## Protocol and files

- Independent code-capacity draws with p = 0.04, pZ = 20p/21 and pX = p/21, with no test drift. Each code has 20,000 shots shared by all methods. The test RNG seeds 105072, 105144 and 105288 have been used. Pilot seeds 104572, 104644 and 104788 are separate. Model seeds set initialization and minibatch order. The five models share training and validation examples. Report mean LER over models, each evaluated on the same shots. There is no voting ensemble.
- Trial 25 used seven message layers, width 16, BCE and scale 1.125. Trial 1 used three layers, width 16, focal loss and scale 1. Both models learn Z priors from X checks. X decoding still runs. A block fails if either residual has nonzero syndrome, or if both syndromes match but a logical parity is wrong. Checkpoint selection used block error at ten BP steps on 4,000 validation shots. Gradients came from the pre-BP loss on Z errors. See OPTUNA.md for the training and search protocol.
- Native float32 normalized min-sum, factor 0.8, message magnitude capped at 20. The fixed mode returns the hard decision at the cap. The early mode checks signs after each sweep separately for each shot and component. Hard outputs follow the PyTorch sigmoid threshold convention. An all-zero syndrome with strictly positive priors can return zero immediately. Eight-way vectorization refills finished slots. The lookup holds 30,856 float32 values. Compared with direct inference, the maximum observed prior discrepancy was below 0.000003. No six-step correction differed on the full test under either stopping rule. Every cached 15-step failure flag agreed with direct evaluation on [[72,12,6]].
- For each contrast, average the paired differences across the five fixed checkpoints within each shot. Resample 20,000 shot indices with replacement 20,000 times via the equivalent multinomial distribution of these differences. Use the 2.5th and 97.5th percentiles. Intervals condition on the fitted checkpoints and do not cover hyperparameter selection or training variability. They are pointwise without adjustment for multiple comparisons. The separate seed SD describes training variation.
- Timed calls include input checks, prior inference or lookup where applicable, BP for both components and conversion to CPU hard decisions. Exclude model loading, one-time table generation, simulation and scoring. Calls use paired inputs in randomized method order. After ten warmups per setting, each of five seeds contributes 501 single calls and 101 batches of 64 for the primary [[72,12,6]] run, 301 and 61 for the other codes and secondary timing runs. Use pooled medians within a run. Measurements are machine-specific and share a single laptop. Changes in load or power state can shift the medians.
- Under results/v7/replication each code has data.json, counts.csv, summary.csv, paired.csv, masks.npz and iterations.npz. Paired gains equal reference minus candidate. In transitions.csv each nij counts shots going from state i to j, with 0 for success, 1 for mismatch and 2 for wrong logical class after a syndrome match. split.csv contains the component-prior controls, control.csv the six-step empirical comparisons. runtime.csv, direct.csv and control_time.csv have per-seed and pooled timings in seconds with companion raw files in nanoseconds. setup.csv records compilation of lookup values in seconds. hardware.json records the environment. Verification files include agreement.csv, direct_checks.csv and, for [[72,12,6]], deep_agreement.csv.

## Replay

From the repository root, with the dependencies and training splits in OPTUNA.md, g++ on PATH, CUDA and Matplotlib installed, run the following commands in PowerShell. Choose an unused output directory. With BB_REPLAY_DIR unset, the statistics and plotting scripts read the archived results directly. Full runs guard against overwriting completed measurements.

```powershell
$env:BB_REPLAY_DIR = 'runs/v7/replication_replay'
python -B analysis/v7/replication_engine.py
python -B analysis/v7/replication_eval.py --pilot
python -B analysis/v7/replication_eval.py
python -B analysis/v7/replication_stats.py
python -B analysis/v7/replication_timing.py
python -B analysis/v7/replication_direct.py
python -B analysis/v7/replication_audit.py
python -B analysis/v7/replication_control.py
python -B analysis/v7/mechanism_transfer.py
python -B analysis/v7/replication_plot.py
```

The evaluation reuses archived weights after verifying their hashes. To retrain the additional seeds 3 and 4, run `python -B analysis/v7/replicate_v7.py` in the same environment before evaluation. The study and confirmation folders supply seeds 0–2. For an accuracy-only replay, the first four commands suffice. Separate timing runs from other intensive workloads.

The reference checks cover CSS rank and commutation, native versus PyTorch outputs and stopping times on all three lengths, and archived BP flags at 6, 10, 15, 24 and 100 steps on generator seed 95004. A second local run with the same weights reproduced all 126 outcome and 31 iteration arrays on [[72,12,6]] exactly. Both larger codes passed the short replay. This checks repeatability on the original system.
