# Figures for the paper (review-figures branch)

This branch collects every figure that was made or redrawn while answering the
October 2026 review memo, ready to be put into the next draft. It does not
change any manuscript text, and it is not merged into `main`.

- `figures/`: the eight figures as vector PDFs, ready for LaTeX. They are the
  v5 figures (`paper/v5/figures/`), copied here unchanged.
- `figures/png/`: the same eight figures as 200-dpi PNGs, for Google Docs or
  Word, made from the PDFs with `pdftoppm -r 200`.
- `response_figures/M5_calculation.png`: the worked LLR-ratio calculation for
  the review response (item M5). It belongs in the response document, not in
  the paper.

The scripts that make the figures are already on `main` and so are on this
branch too: `figures/gen_*.py` for the data figures and `figures/diagrams/*.tex`
(TikZ) for the diagrams. `bash figures/make_all_figures.sh paper/v6/figures`
rebuilds them all (needs matplotlib, numpy and pdflatex with TikZ).

| Paper figure | File | Review item it answers | What changed since the reviewed draft | Where it goes | Source |
|---|---|---|---|---|---|
| Fig. 1, TannerGNN architecture | `fig_tannergnn_arch.pdf` | M4 (FiLM input is p), editorial fix | FiLM input labelled p; "(L = 3)" label removed | Sec. 3.1 (TannerGNN) | `figures/diagrams/fig_tannergnn_arch.tex` |
| Fig. 2, training and evaluation pipeline | `fig_experimental_pipeline.pdf` | M1 | Redrawn: loss on q_j, gradients to the GNN only, checkpoint selection with 10-iteration flooding BP in its own box (was Fig. 3) | Sec. 3.2 (Training) | `figures/diagrams/fig_experimental_pipeline.tex` |
| Fig. 3, baseline decomposition on [[288,12,18]] | `fig_F1_baseline_decomp.pdf` | none named in the memo | Regenerated from stored data for v5; no review item asks for a change | Sec. 5.1 (decoder configuration sensitivity) | `figures/gen_F1_baseline_decomp.py`, `results/tables_v2/decomposition.json` |
| Fig. 4, GNN+OSD vs. serial BP-OSD | `fig_F4_phase4_ler.pdf` | M12, R5 | Wilson intervals for BP-OSD, seed ranges for GNN+OSD; only points where every seed survives Holm are marked (p = 0.05) | Sec. 5.4 (development/evaluation mismatch) | `figures/gen_F4_phase4_ler.py`, `results/tables_v2/gnn_vs_bposd.json` |
| Fig. 5, mean-prior vs. oracle BP-OSD | `fig_F2_oracle_gap.pdf` | R4, R5 | New figure: LER against sigma for each code, no lines across codes, colour-blind-safe colours (replaces `fig_F2_oracle_vs_distance.pdf`) | Sec. 5.5 (per-qubit calibration gap) | `figures/gen_F2_oracle_gap.py`, `results/tables_v2/oracle_mean.json` |
| Fig. 6, drift experiment | `fig_F3_drift_adaptation.pdf` | M10, R5 | Rebuilt from the re-run drift experiment; reads `results/drift/drift.json` instead of hard-coded numbers (was Fig. 7) | Sec. 5.6 (drift adaptation) | `figures/gen_F3_drift_adaptation.py`, `results/drift/drift.json` |
| Fig. 7, circuit-level oracle gap | `fig_F6_circuit_oracle.pdf` | M11, M13 (context) | Regenerated from stored data for v5 | Sec. 5.7 (circuit-level evaluation) | `figures/gen_F6_circuit_oracle.py`, `results/circuit_v2/oracle_v4_*.json` |
| Fig. 8, interleaved GNN-BP pipeline | `fig_interleaved_pipeline.pdf` | R3, M4 | Moved to Appendix A as an unevaluated variant; FiLM input labelled p | Appendix A (unevaluated variants) | `figures/diagrams/fig_interleaved_pipeline.tex` |

The "what changed" column follows `docs/REVISION_v5.md`. For Figs. 3 and 7 that
file names no change, so the only known difference is that they were rebuilt.

## Not on this branch

- No new figure was made after v5. The v6 changes so far (the decoder-prior
  column in Table 11 and a placeholder in the data availability statement) are
  text and table edits, not figures.
- A Venn or upset-style figure of the BP and BP-OSD failure sets (M7) was
  suggested but has not been made.
- The figures were not rebuilt from their scripts on this branch, because the
  machine that made the branch has neither matplotlib nor pdflatex. They are
  byte-identical copies of the committed v5 figures.
