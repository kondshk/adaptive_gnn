# V6 figure sources

Run `python -B analysis/v6/reproduce.py --figures` in a disposable copy
of the repository. The figure builder uses pdfLaTeX with TikZ and
Matplotlib. It rebuilds the eight vector PDFs here and refreshes review
previews in `figures/png` when Poppler's pdftoppm is on PATH.

| Figure | PDF stem | Editable source from repository root |
|---|---|---|
| 1 | fig_tannergnn_arch | analysis/v6/diagrams/fig_tannergnn_arch.tex |
| 2 | fig_experimental_pipeline | analysis/v6/diagrams/fig_experimental_pipeline.tex |
| 3 | fig_F1_baseline_decomp | figures/gen_F1_baseline_decomp.py |
| 4 | fig_F4_phase4_ler | figures/gen_F4_phase4_ler.py with PAPER_V6=1 |
| 5 | fig_F2_oracle_gap | figures/gen_F2_oracle_gap.py |
| 6 | fig_F3_drift_adaptation | analysis/v6/figures.py and tables.py |
| 7 | fig_F6_circuit_oracle | analysis/v6/figures.py and tables.py |
| 8 | fig_interleaved_pipeline | analysis/v6/diagrams/fig_interleaved_pipeline.tex |

Figure 4 separates the markers horizontally. Figure 5 corresponds to
Table 9(a) only. Figures 6 and 7 resample whole streams or profiles.
No curve is smoothed. The worked calculation in response_figures is
for the reviewer response only. The build uses the eight PDFs.
