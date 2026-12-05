# Source check (final): Hiring as a Race Against Poaching

Dec 5, 2026 · @EH

The cited sources support the paper's claims in substance. Three sentences need small wording changes (lines 112, 196 and 269 of `main.tex`), five bibliography entries need edits, and the notes file needs four small fixes. Two journal articles were read only in other versions, so their journal page numbers remain unverified.

## Scope and versions read

- **Paper, bibliography and notes:** `paper/main.tex`, `paper/references.bib` and `selection_by_departure_sources.md` at commit `5bebf43` (5 December 2026) of [EliasHaddad00/Hiring\_RL\_Research](https://github.com/EliasHaddad00/Hiring_RL_Research). Line numbers refer to `main.tex` at that commit.
- **Vaupel and Yashin (1985):** the author's PDF, a scan of printed pages 179 to 211. Wording was taken from the page images for pages 179, 180, 185, 186 and 188, because the text layer has recognition errors.
- **Jarosch and Pilossoph:** the supplied file is named for the Review of Economic Studies article but is NBER Working Paper 24200 (January 2018). All page numbers below are the working paper's.
- **Brown and Uru (2024):** read as Chapter 2 (pages 9 to 47) of Cagin Uru's Duke dissertation, *Essays in Sequential Search* (2026). The chapter says it is based on the journal paper. It is not the journal article.
- **All other sources:** opened on the web by an automated research run on 5 December 2026. Versions and links are in the summary table.
- **Quotations:** one short phrase per source, with its page or section. Everything else is paraphrased with a location.

## Summary table

Seven method sources are supported as written, five need a wording change in the paper, and the five calibration sources were checked as bibliographic records only.

| Key in `references.bib` | Verdict | How much was read | Version and link |
| --- | --- | --- | --- |
| `vaupel1985` | Supported; optional softening | Full text | Author's PDF (scan). Venue from the [Crossref record](https://api.crossref.org/works/10.2307/270850) |
| `jarosch2019` | Supported against the working paper; journal version not verified | Full text of the working paper; record only for the journal article | [NBER Working Paper 24200](https://www.nber.org/system/files/working_papers/w24200/w24200.pdf), January 2018 |
| `brownuru2024` | Supported with a wording change | Full chapter, dissertation version; abstract and record only for the journal article | Uru, Duke dissertation (2026), Chapter 2. Journal record: [doi 10.1287/mnsc.2022.00203](https://pubsonline.informs.org/doi/10.1287/mnsc.2022.00203) |
| `qin2026` | Supported with a wording change | Abstract and Section 1 | [arXiv:2610.13775v2](https://arxiv.org/pdf/2610.13775v2), 12 October 2026 |
| `aouad2025` | Supported with a wording change | Abstract and Section 1 | [arXiv:2507.07508v2](https://arxiv.org/html/2507.07508v2), 2 April 2026 |
| `brown2020` | Supported | Abstract, Sections 1 to 2.1 | [Publisher PDF](https://jimsmith.host.dartmouth.edu/wp-content/uploads/2022/04/Dynamic-Selection-Problems.pdf) hosted by the second author |
| `nakhleh2021` | Supported | Abstract, Sections 1 to 3.1 | [NeurIPS 2021 proceedings PDF](https://proceedings.neurips.cc/paper/2021/file/0768281a05da9f27df178b5c39a51263-Paper.pdf) |
| `schulman2017` | Supported | Abstract | [arXiv:1707.06347v2](https://arxiv.org/abs/1707.06347) |
| `huang2022` | Supported | Abstract | [arXiv:2006.14171v3](https://arxiv.org/abs/2006.14171), which gives the FLAIRS DOI |
| `raffin2021` | Supported with a wording change | Pages 1 to 3 | [JMLR PDF](https://www.jmlr.org/papers/volume22/20-1364/20-1364.pdf) |
| `zaheer2017` | Supported | Sections 1 to 3.1 | [NeurIPS 2017 proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf) |
| `agarwal2021` | Supported with a wording change | Abstract, Sections 1 to 2, Table 1 | [NeurIPS 2021 proceedings PDF](https://proceedings.neurips.cc/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) |
| `sackett2023` | Record confirmed; one field missing | Record only | [RePEc record](https://ideas.repec.org/a/cup/inorps/v16y2023i3p283-300_1.html) |
| `shrm2025` | Record confirmed | Title page and survey note | [SHRM PDF](https://www.shrm.org/content/dam/en/shrm/research/2025-recruiting-benchmarking-report.pdf) |
| `gem2025` | Record confirmed | Title page and data note | [Gem PDF](https://lp.gem.com/rs/972-IVV-330/images/2025%20Recruiting%20Benchmarks%20-%20Gem.pdf) |
| `ashby2024` | Record confirmed; note needs a correction | Page heading and data note | [Ashby page](https://www.ashbyhq.com/talent-trends-report/reports/2023-trends-report-offer-acceptance-rates) |
| `cronofy2024` | Record confirmed | Page heading and survey note | [Cronofy page](https://www.cronofy.com/reports/candidate-expectations-report-2024) |

## Details per source

### Selection by departure (lines 121 to 123)

The paper says: "When members of a population leave at rates that depend on a hidden trait, the remainder is a selected group: the frailest die first \[`vaupel1985`\], and the able find work first, so unemployment duration signals ability \[`jarosch2019`\]." Both sources support it.

**`vaupel1985`.** Page 186 says mean relative risk among survivors falls over time as "death selectively removes the frailest members of the population". Pages 180 and 207 extend the argument from death to any exit process, and page 180 names the unemployed finding jobs as one. The source describes a higher death rate for the frail, not a strict order of death, so "tend to die first" is the exact reading.

**`jarosch2019`.** Page 6 of the working paper says "higher worker types x will exit unemployment faster". Page 1 says duration carries information about a worker's ability, and footnote 2 on that page names the effect dynamic selection. Pages 10, 11 to 12 and 20 repeat the point. The mechanism is that abler workers pass a firm-specific skill cutoff at more firms (Proposition 1, page 11).

The paper cites the journal article without a page number, which matches what was read. The journal article (pages 1631 to 1665) was not opened. Its published abstract, in the Crossref record, still uses the term dynamic selection.

### Variants of Pandora's problem (lines 107 to 112)

The paper says these variants "add deadlines after which a box can no longer be opened or selected \[`qin2026`\], staged inspection, with job recruitment as a motivating case \[`aouad2025`\], and alternatives that may vanish during the search and are acquired only with some probability \[`brownuru2024`\]; all are solved by threshold or index rules, without learning."

The three descriptions are supported. The closing clause is not: none of the three papers solves its problem exactly, and none describes its rule as an index rule.

**`qin2026`.** The abstract says "each box has a publicly known deadline for both opening and selection". The result is a threshold strategy that guarantees half of the optimal expected utility. The abstract does not say whether value distributions are known. The introduction uses a hiring story as motivation: a candidate may take another offer before the employer decides.

**`aouad2025`.** Section 1 says "consider job recruitment, an application discussed in Weitzman", with interviews as the box-opening actions. A box can be partly opened at a lower cost before it is fully opened. The abstract reports a hardness result, near-optimal solutions from relaxations, and an exact characterisation only in special cases. It recommends threshold-based policies and does not say whether distributions are known.

**`brownuru2024`**, dissertation version:

| Question | Answer | Where |
| --- | --- | --- |
| Can alternatives become unavailable during the search? | Yes. While one alternative is explored, every other alternative, explored or not, may randomly become unavailable. | p. 16 |
| Does that depend on the alternative's value or quality? | No. The model section says: "We assume that this occurs independently across alternatives". The survival probability is set by the alternative's type, and the authors call the disappearance exogenous. Section 2.4 further assumes one survival probability for all types. | pp. 15, 16, 46 |
| Is acquisition uncertain? | Yes. An offer succeeds with a probability that depends on the alternative's type and does not fall as the offer price rises. A rejected alternative is lost. Acquisition costs are assumed independent of values. | pp. 16 to 17, 46 |
| What policies are analysed, and is there learning? | The dynamic program is described as hard to solve. A threshold policy from a relaxation is shown to be asymptotically optimal with many alternatives. "Lagrangian priority" policies, described as greedy threshold policies, reach a factor of 1 − 1/e of optimal under conditions. Value distributions are known, so there is no learning. Pandora's rule can perform arbitrarily badly. | pp. 4, 5, 10, 11 |
| Is hiring an example? | As motivation only: organisations hiring employees, firms attracting talent, firms searching for new hires. The numerical studies cover disappearing alternatives and housing search calibrated with Redfin data. | pp. 9, 14, 17; Section 2.5 |

The first half of the paper's sentence is accurate for this source. "Solved by threshold or index rules" overstates it: the authors prove performance guarantees for threshold and priority policies. The journal article was not opened; its abstract, in the Crossref record, describes the same model and the same kind of result.

### Lagrangian relaxation and NeurWIN (lines 112 to 118)

**`brown2020`.** Supported. The abstract and pages 3029 to 3030 describe a Lagrangian relaxation of the constraint that limits how many items may be selected. The Lagrangian value "provides an upper bound on the value of an optimal policy". Applicant screening is one of two large examples, and a Lagrangian index policy is analysed.

**`nakhleh2021`.** Supported. The abstract proposes "a neural Whittle index network". Section 1 explains that the index of an arm is computed from that arm's state, and that the network is trained through a one-arm problem with deep reinforcement learning.

### Agents (lines 195 to 208)

**`schulman2017`.** Supported. The abstract introduces methods "which we call proximal policy optimization (PPO)".

**`huang2022`.** Supported. The abstract describes the usual practice of masking out invalid actions and sampling only from valid ones, and gives a theoretical justification for it.

**`raffin2021`.** Supported for Stable-Baselines3, with one addition needed. Page 1 describes a framework "implementing seven commonly used model-free deep RL algorithms", and page 3 lists them. Masked PPO is not among them. The repository pins `sb3-contrib==2.9.2` and its training code uses `MaskablePPO` from that package.

**`zaheer2017`.** Supported. Theorem 2 shows that a permutation-invariant set function decomposes into a sum of per-element embeddings followed by a transformation. Section 3.1 says the key is to "add up all representations and then apply nonlinear transformations". The paper's pooled actor passes the mean of the embeddings and the number of candidates, which together carry the same information as the sum.

### Metric and decision rule (line 269)

**`agarwal2021`.** Supported with a wording change. The abstract advocates interval estimates and interquartile means, and Table 1 defines the interquartile mean across all runs. Footnote 3 in Section 2 says: "A run can be different from using a fixed random seed." The unit in the source is the independent run, where the paper says the training seed.

### Calibration sources (lines 164, 484, 557 to 562)

Only the bibliographic records and the notes in `references.bib` were checked. The figures the paper takes from these sources were not re-checked.

| Key | What the source shows |
| --- | --- |
| `shrm2025` | Title as in the entry. Survey of 2,371 SHRM members, fielded 9 January to 3 March. |
| `gem2025` | Headed "Recruiting Benchmarks Report", 2025 edition. Customer data from January 2021 to December 2024. |
| `ashby2024` | Published 6 June 2024. It analyses "230K applications that reached the offer stage", January 2021 to March 2024. |
| `cronofy2024` | Title as in the entry. About 12,000 candidates in seven countries. |
| `sackett2023` | Industrial and Organizational Psychology, volume 16, issue 3, pages 283 to 300. |

## Corrections to the notes file

Every quotation in `selection_by_departure_sources.md` matches its source word for word. Four details need fixing.

| Place in the notes | Correction |
| --- | --- |
| Vaupel and Yashin, opening paragraph, "page uncertain (179 or 180)" | It is on page 180. Page 179 is the title page and has no body text. The part of the quotation after the second ellipsis ("In many such collections…") opens the second paragraph. |
| Vaupel and Yashin, pages 185 and 188, the symbol z(a) | The source has z with a bar, the mean relative risk among survivors. Without the bar, z is one individual's relative risk in that chapter. |
| Jarosch and Pilossoph, page 11, "the next text says higher types … exit faster" | That text runs onto page 12. Page 6 states the point directly and is a better page to cite for it. |
| Vaupel and Yashin, "the PDF itself carries no journal running header" | The pages do have running heads, which give the authors' names and a short title. None names the volume, so the conclusion stands. |

Confirmed as written, with wording and page both correct:

- Vaupel and Yashin: page 186 (death selectively removing the frailest), page 185 (differential selection), page 188 (the two-group example), and pages 180 to 181 (the labour-mobility references).
- Jarosch and Pilossoph: page 1, footnote 2, page 10, page 11 (first sentence) and page 20. The notes label these as working-paper pages, which is right.

## Bibliography corrections

Five of the seventeen entries need an edit; the other twelve are correct as they stand.

### Venue of Vaupel and Yashin (1985)

The inferred venue is confirmed: Sociological Methodology, volume 15, 1985, pages 179 to 211, DOI 10.2307/270850.

- **Primary record:** Crossref, deposited by JSTOR, lists the title under Sociological Methodology, volume 15, 1985, first page 179. The DOI resolves to JSTOR stable item 270850.
- **End page:** 211 is the last page of the chapter in the author's PDF.
- **Editor and publisher:** Nancy B. Tuma, Jossey-Bass, San Francisco. This comes from the first author's own later citation of the chapter, not from a publisher or catalogue record.
- **Entry type:** Crossref and JSTOR treat the series as a journal, so `@article` is supported. The work is chapter 6 of an annual volume and calls itself a chapter, so `@incollection` with the editor is also defensible.
- **Not to be confused with:** Vaupel and Yashin, "Heterogeneity's Ruses", The American Statistician 39(3), pages 176 to 185, 1985.

### Entries to change

| Key | Change | Reason |
| --- | --- | --- |
| `vaupel1985` | Add the DOI. Remove the "VENUE NOT CONFIRMED" comment. | Venue confirmed as above. |
| `brownuru2024` | `Uru, C.` becomes `Uru, Cagin`. Replace the "ABSTRACT ONLY" comment: the work was read as Chapter 2 of the author's Duke dissertation (2026). | Name from the dissertation title page. The comment's instruction not to claim whether unavailability depends on value no longer applies: the chapter states it does not. |
| `zaheer2017` | `Poczos, Barnabas` becomes `P{\'o}czos, Barnab{\'a}s`; `Smola, Alexander` becomes `Smola, Alexander J.` | Diacritics and middle initial, from the record of the proceedings paper; the proceedings PDF itself was not re-opened for this. |
| `sackett2023` | Add `number = {3}`. | The RePEc record gives volume 16, issue 3. |
| `ashby2024` | In the note, "230K offers" becomes "230K applications that reached the offer stage". | The page's own description of its data. The year 2024 is right, despite "2023" in the URL. |

```bibtex
@article{vaupel1985,
  author  = {Vaupel, James W. and Yashin, Anatoli I.},
  title   = {The Deviant Dynamics of Death in Heterogeneous Populations},
  journal = {Sociological Methodology},
  volume  = {15},
  pages   = {179--211},
  year    = {1985},
  doi     = {10.2307/270850}
}

@article{brownuru2024,
  author  = {Brown, David B. and Uru, Cagin},
  title   = {Sequential Search with Acquisition Uncertainty},
  journal = {Management Science},
  volume  = {70},
  number  = {11},
  pages   = {7712--7729},
  year    = {2024},
  doi     = {10.1287/mnsc.2022.00203}
}

@inproceedings{zaheer2017,
  author    = {Zaheer, Manzil and Kottur, Satwik and Ravanbakhsh, Siamak and P{\'o}czos, Barnab{\'a}s and Salakhutdinov, Ruslan and Smola, Alexander J.},
  title     = {Deep Sets},
  booktitle = {Advances in Neural Information Processing Systems 30},
  year      = {2017}
}

@article{sackett2023,
  author  = {Sackett, Paul R. and Zhang, Charlene and Berry, Christopher M. and Lievens, Filip},
  title   = {Revisiting the design of selection systems in light of new findings regarding the validity of widely used predictors},
  journal = {Industrial and Organizational Psychology},
  volume  = {16},
  number  = {3},
  pages   = {283--300},
  year    = {2023},
  doi     = {10.1017/iop.2023.24}
}

@misc{ashby2024,
  author       = {{Ashby}},
  title        = {Offer Acceptance Rates},
  howpublished = {Talent Trends Report},
  year         = {2024},
  url          = {https://www.ashbyhq.com/talent-trends-report/reports/2023-trends-report-offer-acceptance-rates},
  note         = {Vendor customer data, 230K applications that reached the offer stage, January 2021 to March 2024}
}
```

### Entries confirmed as they stand

`jarosch2019`, `brown2020`, `qin2026`, `aouad2025`, `nakhleh2021`, `schulman2017`, `huang2022`, `raffin2021`, `agarwal2021`, `shrm2025`, `gem2025`, `cronofy2024`.

- **Jarosch and Pilossoph:** the Crossref record gives Review of Economic Studies 86(4), pages 1631 to 1665, print date July 2019.
- **arXiv entries:** no published version was found for `qin2026`, `aouad2025` or `schulman2017`. `huang2022` already cites the published FLAIRS version with its DOI.
- **Optional page ranges:** the three NeurIPS entries have no pages. Secondary records, not opened directly, give 828 to 839 for `nakhleh2021`, 3394 to 3404 for `zaheer2017` and 29304 to 29320 for `agarwal2021`.

## Proposed wording changes

Three sentences need a change and one change is optional. They are listed smallest first.

| Line | Current wording | Proposed wording | Reason |
| --- | --- | --- | --- |
| 121 to 122 (optional) | "the frailest die first" | "the frailest tend to die first" | Page 186 describes selective removal at a higher rate, not a strict order. |
| 269 | "the unit of analysis is the training seed" | "the unit of analysis is the independent training run (one per seed)" | The source's unit is the run, and it notes that a run can differ from a fixed seed. |
| 196 | "as implemented in Stable-Baselines3 \[`raffin2021`\]" | "as implemented in Stable-Baselines3 \[`raffin2021`\] and its SB3-Contrib package" | The cited paper lists seven algorithms without masked PPO. The code imports `MaskablePPO` from `sb3_contrib` (`experiments/hiring/training.py`, line 175). |
| 112 | "all are solved by threshold or index rules, without learning" | "all are handled by threshold rules with proven guarantees, not by learned policies" | None of the three papers solves its problem exactly: one proves a 1/2 approximation, one proves hardness and near-optimal relaxations, one proves asymptotic and constant-factor guarantees. None calls its rule an index rule. Only Brown and Uru state that distributions are known. |

The other checked sentences, at lines 107 to 111, 113 to 118, 123 and 206 to 208, are accurate as written.

One optional addition would sharpen the paper's contribution. After the Brown and Uru citation on line 111, the paper could say that departures in that model do not depend on an alternative's value. The paper's own setting has quality-dependent departures, so the contrast is direct.

## Sources not opened and what remains unverified

Two journal articles were read only in other versions, and a few smaller points rest on secondary records.

| Item | What blocked it | What would close it |
| --- | --- | --- |
| Jarosch and Pilossoph, Review of Economic Studies 86(4), pages 1631 to 1665 | Publisher paywall. The supplied file is the working paper. | The published PDF, to give journal page numbers and confirm the wording survives in print. |
| Brown and Uru, Management Science 70(11), pages 7712 to 7729 | The publisher's page refused automated access. | The journal PDF, to confirm the dissertation passages appear in the article. |
| Editor and publisher of Sociological Methodology, volume 15 | The JSTOR front matter was not opened; the details come from the author's own citation. | A JSTOR or library-catalogue view of the volume's front matter. |
| Whether value distributions are known in Qin et al. and Aouad et al. | Not stated in either abstract; later sections were not read for this. | Reading each paper's model section. |
| Page ranges for the three NeurIPS entries | Taken from secondary records. | The NeurIPS proceedings index. |
| Figures drawn from the five calibration sources | Outside this check, which covered their bibliographic records only. | A separate pass against the table in `experiments/configs/README.md`. |

No source was contacted, and no account or access request was made.
