# Paper

`main.tex` is the ICML 2026 source (at most 5 pages, excluding references and the contribution statement). Status, Dec 4: every section is written from the final verdicts. The body was cut by steps A to I of the cut list (`notes/verdict_review_dec1.md`, "Page count"): it ended 7.3 pages in before and ends 6.6 pages in now, so it is **still about 1.6 pages over the limit**; the next cuts are the owner's decision (pull request `paper-five-page-cut`). The tuning table and the estimate table are in the supplement, with their key figures in the body. Open owner items: author name and email, the tag in "Reproducibility", the contribution statement. It compiles (Dec 4, MiKTeX, 13 pages; no undefined reference; one overfull line, a URL in the references).

## Style files

The ICML 2026 style files are not in the repository. Download
`https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip` and put `icml2026.sty`,
`icml2026.bst`, `fancyhdr.sty`, `algorithm.sty` and `algorithmic.sty` next to `main.tex`
(or upload the zip's contents with `main.tex` and `references.bib` to Overleaf).

## Build

```
latexmk -pdf main.tex
```

## Rules

- A reference goes into `references.bib` only after the paper has been opened and read.
- Figures are vector files written by `experiments/analysis/` into `paper/figures/`, tables into `paper/tables/`.
  `python experiments/analysis/make_figures.py` regenerates all of them from saved results (`make figures`
  calls the same script). Cells show `--` until the final runs are scored; `tables/prov.tex` removes the
  provisional mark once the rules have evaluation-pool scores.
- Every number in the text comes from a file under `results/`; prototype numbers are never results.
