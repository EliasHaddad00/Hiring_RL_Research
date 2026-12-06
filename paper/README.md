# Paper

`main.tex` is the ICML 2026 source (at most 5 pages, excluding references and the contribution statement). Status, Dec 6: final. `main.pdf` in this folder is the submitted report. Every section is written from the final verdicts. The body was cut in two passes (7.3 pages, then 6.7, then 4.9, merged; with the four wording changes of the outside source check of Dec 5, merged as pull request `paper-source-check`, the body ends three lines above the bottom of page 5 and the references start on page 6). Slack is those three lines: an added sentence must be paid for with a removed one. The tuning table, the estimate table and the detail cut from the verdict paragraphs are in the supplement, their key figures in the body. The curve figure of the body is drawn 1.60 inch high, the supplement figure 1.08 inch per row so that it fits one page with its caption (`fig_curves.py`). No placeholder is left. "Reproducibility" names the tag `final-submission`, which exists and marks the submitted version. It compiles (Dec 5, MiKTeX, 11 pages; no undefined reference, no overfull line, no float too large).

## Style files

The ICML 2026 style files are not in the repository. From the repository folder, with the project
environment, fetch them into this folder:

```
python experiments/scripts/paper_setup.py
```

By hand instead: download `https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip` and put
`icml2026.sty`, `icml2026.bst`, `fancyhdr.sty`, `algorithm.sty` and `algorithmic.sty` next to `main.tex`
(or upload the zip's contents with `main.tex`, `references.bib`, `tables/` and `figures/` to Overleaf).

## Build

`latexmk` needs Perl (on Windows: MiKTeX plus a Perl such as the one shipped with Git for Windows).
In this folder:

```
latexmk -pdf main.tex
```

Expected: `main.pdf`, 11 pages, the body ending on page 5. A rebuild should match the committed
`main.pdf` in text.

## Rules

- A reference goes into `references.bib` only after the paper has been opened and read.
- Figures are vector files written by `experiments/analysis/` into `paper/figures/`, tables into `paper/tables/`.
  `python experiments/analysis/make_figures.py` regenerates all of them from saved results (`make figures`
  calls the same script). Cells show `--` until the final runs are scored; `tables/prov.tex` removes the
  provisional mark once the rules have evaluation-pool scores.
- Every number in the text comes from a file under `results/`; prototype numbers are never results.
