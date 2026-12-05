# Paper

`main.tex` is the ICML 2026 source (at most 5 pages, excluding references and the contribution statement). Status, Dec 5: every section is written from the final verdicts. The body was cut in two passes (7.3 pages, then 6.7, then 4.9, merged; with the four wording changes of the outside source check of Dec 5 the body ends three lines above the bottom of page 5 and the references start on page 6; in review, pull request `paper-source-check`). Slack is those three lines: an added sentence must be paid for with a removed one. The tuning table, the estimate table and the detail cut from the verdict paragraphs are in the supplement, their key figures in the body. The curve figure of the body is drawn 1.60 inch high, the supplement figure 1.08 inch per row so that it fits one page with its caption (`fig_curves.py`). No placeholder is left. "Reproducibility" names the tag `final-submission`, which does not exist yet: it is created on the commit of the final PDF, on the owner's word. It compiles (Dec 5, MiKTeX, 11 pages; no undefined reference, no overfull line, no float too large).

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
