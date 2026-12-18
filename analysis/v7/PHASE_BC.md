# Fixed-rate inference and fresh paired evaluation

These follow-ups use frozen weights. Phase B checks implementation costs. Phase C measures logical error at eight nominal rates on [[72,12,6]] under the original independent component channel with bias 20. The optional review copy keeps the original five-seed paper results and adds only the new comparison of those same models and standard baselines.

## Findings

The five original checkpoints lowered mean block LER versus plain flooding BP at both budgets at every rate studied. The 1% point is preliminary. At 4%, GNN-BP-10 reached 9.23% versus 10.82% for BP-10. The paired reduction was 1.59 percentage points (pointwise 95% interval 1.40–1.78). This independent 14.70% relative reduction is separate from the 12.55% in the original experiment. At 100 steps the rates were 8.003% and 8.55%. Plain BP-24 reached 9.345%, with an inconclusive 0.115 percentage point advantage for GNN-BP-10 (interval −0.077 to 0.308). Serial BP-OSD achieved 7.085%.

The reduced graph had 34 more failures than the full Z-only model at 4%, but 106 fewer at 8%. Only one matched training seed is available. The sign of that difference varies across rates. LUT and direct A4 produced identical Z hard estimates on all 160,000 shots and use identical X processing. Their largest absolute Z prior discrepancy was below 0.000003. The direct A4 and LUT implementations took 0.0021156 and 0.0000627 median seconds for one shot, excluding table construction (0.0304 seconds per rate). Serial BP-OSD took 0.0000410 seconds. For 64 shots the medians were 0.0203336, 0.0006940 and 0.0015000 seconds respectively. Optimized BP-10 and BP-24 took 0.0000405 and 0.0000471 seconds per single call. Any speed advantage depends on implementation, setup amortization, batch size and comparator.

The more conservative paper is v6 with the fresh comparison and no A4 or LUT claim in its main text. The original v6 tree is intact. The assembled follow-up in output/pdf adds Figure 4 and a separate results paragraph, updates methods and availability wording, removes one duplicate reference, and adjusts float placement. Original table and abstract estimates are retained. A4 deployment and retraining uncertainty need separate follow-up.

## Data and estimands

Results are under results/v7/phase_bc. The pilot draws 1,024 shots each at 1%, 4% and 8% with generator seeds 79001, 79004 and 79008. The separate study draws 20,000 shots at each integer percent from 1 through 8 with seeds 77001 through 77008. Every decoder sees the same inputs within a rate. No weights, iteration budgets or checkpoints were selected using these draws. The saved Boolean arrays contain one block failure flag per shot for each decoder plus two component flags. The original generator and the model weights in results/headline_v2 and results/v7/phase_a suffice to recreate the inputs and decoders.

BP10, BP24 and BP100 are fixed-step flooding min-sum, alpha 0.8, common nominal LLR, clamp 20. BP24 is an exploratory reference chosen from earlier data. OSD uses serial min-sum, matched component rates, early termination, a 100-step cap and OSD-CS order 10. V6_10 and V6_100 average the five original checkpoints, selected at 10 steps. A0, A1 and A4 refer to the single-seed validation selections in PHASE_A.md. All three use 10 BP steps. A0 and A1 have identical learned parameters with different application to X. A4 uses a smaller graph and leaves X to BP. LUT tabulates the A4 Z prior. Every decoder scores the union of physical-syndrome mismatches and logical flips after checking both components.

absolute.csv gives Wilson bounds for individual decoders. For the five-model means and paired differences in paired.csv, resample whole shots jointly while fixing the models. Resampling 20,000 times from a multinomial over the discrete per-shot differences preserves this law. The intervals are pointwise and exploratory. There is no correction for examining several rates, and these intervals do not include retraining uncertainty. Fewer than ten discordances suppress a paired interval. A gain is the reference rate minus the model rate in percentage points. Fewer than 100 observed events in a decoder or seed mark a rate as preliminary. Do not pool these experiments with the original headline shots.

## Why a table is possible

The reduced GNN receives one common prior, data nodes with degree three and X-check nodes with degree six. For each nominal rate the data embeddings are initially equal. After the first update, a data embedding depends only on the number of unsatisfied incident checks, and a check embedding depends only on its own syndrome bit. After the second update, a data embedding still depends only on its count. A check now sees a multiset of six counts. Subtracting the check's own bit from each count leaves one of 0, 1 or 2. There are 28 histograms of six items in three bins, hence 56 check types including the check bit.

The final data update sees three check types. These determine the data node's own count as well. There are C(58,3) = 30,856 unordered triples, including triples that might be unreachable on this code. fast.make_table evaluates the actual trained message functions on these states in canonical order. The table holds a float32 adjusted Z LLR for each triple at one prior, taking 123,424 bytes. No error labels, test frequencies or fitted lookup entries are used. In exact arithmetic the construction follows from the three message-passing layers, shared functions and sum aggregation. Floating-point accumulation order, CPU/GPU kernels and batching can change low bits. fresh.csv measures the maximum prior deviation and both hard-vector and failure disagreements separately. Rebuild for each new prior. This table cannot directly serve arbitrary nonuniform priors, online drift or the original two-check-type GNN.

## Native implementation and timing

flood.cpp processes eight independent shots per group and scalar tails. It updates variable totals before all check messages, retaining the original message order and single-precision arithmetic. A g++ build uses -O3 -march=native -ffp-contract=off. fast.py checks every output LLR at steps 10 and 100 for both components under uniform, learned and wide synthetic priors at three rates. The sweep uses deterministic GPU GNN inference with batches of 512, the native CPU kernel and the original PyTorch sigmoid threshold. Original v6 headline data used CPU inference throughout. Last-bit differences can affect some long iterative trajectories. The follow-up is an independent measurement.

cpu_times.py measures CPU-resident uint8 syndrome through CPU hard estimates of both components. The timer excludes input sampling, weight loading, topology and table setup, and scoring. The service shares the same compiled CPU flooding implementation across models. Zero syndrome with strictly positive priors implies zero hard correction, so timed.cpp can bypass that component. It explicitly preserves only the hard decisions for this shortcut. Decoders use fixed iterations otherwise. The benchmark checks service outcomes against all fresh 4% outcomes for plain BP and LUT, and against direct CPU inference for sampled neural batches. The serial ldpc implementation can stop early and is timed separately on the same inputs. The order is randomized per paired sample, with five warmups, 501 single shots and 41 batches of 64. hardware.json records the platform, compiler and table setup times. Times describe this implementation on this machine.

## Reproduction

Run from the repository root with the original dependencies, CUDA GPU and g++ on PATH. Build products live in runs/v7/native. Work in a clean output directory for a new full run. fresh.py refuses to overwrite saved test masks. Generating the summaries and figures from stored results needs only the last three analysis commands below.

```powershell
python -B analysis/v7/fast.py
python -B analysis/v7/fresh.py
python -B analysis/v7/fresh.py --full
python -B analysis/v7/cpu_times.py
python -B analysis/v7/paired_bc.py
python -B analysis/v7/figures_bc.py
```
