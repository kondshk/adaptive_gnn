# Manuscript versions

Each version of the paper has its own folder with the PDF, its LaTeX source,
the bibliography and the figures.

| Folder | Version | Date | Pages | What it is |
|---|---|---|---|---|
| [`reviewed/`](reviewed/) | Reviewed draft | 3 Oct 2026 | 14 | The draft reviewed in the October 2026 review memo. The memo's section, table and figure numbers refer to it. |
| [`v5/`](v5/) | v5 | 16 Oct 2026 | 19 | The revision that answers every item of that memo. |
| `v6/` | v6 | — | — | Final draft (to be added). On the `review-figures` branch it holds the figures for it; see `v6/FIGURES_FOR_PAPER.md`. |

## `reviewed/`

- `STAR_GNN_BB_reviewed.pdf`: the PDF that was reviewed.
- `STAR_GNN_BB_reviewed.tex` and `references.bib`: its LaTeX source, checked against that PDF.
- `figures/`: the eight figures embedded in that PDF.

## `v5/`

- `STAR_GNN_BB_v5.pdf`, `STAR_GNN_BB_v5.tex`, `references.bib` and `figures/`.
- `STAR_GNN_BB_reviewed_to_v5_tracked_changes.pdf`: every edit from the reviewed draft, marked.
- `build_v5.py`: writes `STAR_GNN_BB_v5.tex` from the reviewed source. It lists every edit with the review item it answers, and takes the table rows from `make_tables.py`. Run it from the repository root: `python paper/v5/build_v5.py`.
- `drift_text.py`: writes the drift section from `results/drift/drift.json`; used by `build_v5.py`.

[`docs/REVISION_v5.md`](../docs/REVISION_v5.md) explains each change by review item.
