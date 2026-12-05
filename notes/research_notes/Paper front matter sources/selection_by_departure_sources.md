# Sources for the "selection by departure" effect (dynamic selection / frailty selection)

Checked on 2026-12-05: every quote below was compared with the PDFs by an outside source check and matches word for word; four details were corrected (marked "corrected 2026-12-05"). Report: `source_check_2026-12-05.md` in this folder.

Searched and read on 2026-11-30. Tool note: direct downloads (curl) to every host were refused by the session proxy (403), so all reading went through WebFetch, which extracts the PDF text and answers through a small model. Quotes below are what that tool returned as verbatim from the extracted text. Short quotes that came back in two independent fetches with the same wording are marked "confirmed twice". Before the camera-ready version, a human should check each quote and page number against the PDF; a reader with library access can do this in minutes.

## Q1. Vaupel, Manton & Stallard (1979), Demography 16(3):439-454

### Takeaway
I could not open the full text. The Berkeley mirror gives only the JSTOR cover page; nothing else is freely reachable. The bibliographic details are confirmed. **Do not cite it for a quote**: it may be cited only as a bibliographic record, and the notes must label it as unread.

### Cited Findings
- The Berkeley mirror PDF returned only the JSTOR cover page: title, authors, "Demography, Vol. 16, No. 3 (August 1979), pp. 439-454", publisher Population Association of America, stable URL jstor.org/stable/2061224. It contained no article text, as in earlier attempts. — [Berkeley mirror](https://u.demog.berkeley.edu/~jrw/Biblio/Eprints/%20T-V/vaupel.etal.1979.pdf)
- RePEc record: Demography 16(3), 1979, pp. 439-454, August, DOI 10.2307/2061224, publisher Springer/PAA, "No abstract is available for this item", full text restricted to subscribers. — [IDEAS/RePEc](https://ideas.repec.org/a/spr/demogr/v16y1979i3p439-454.html)
- Reading depth: **bibliographic record only** (not even an abstract).

BibTeX (bibliographic record only; content NOT read):
```bibtex
@article{vaupel1979impact,
  author  = {Vaupel, James W. and Manton, Kenneth G. and Stallard, Eric},
  title   = {The Impact of Heterogeneity in Individual Frailty on the Dynamics of Mortality},
  journal = {Demography},
  volume  = {16},
  number  = {3},
  pages   = {439--454},
  year    = {1979},
  doi     = {10.2307/2061224}
}
```

### Inferences
- The same authors' 1985 chapter (Q2), which I could read, states the mechanism plainly. It is the safer frailty-literature citation.

### Gaps
- No passage or page number can be given for the 1979 paper. It may be scanned images that the text extractor cannot read, but I could not download it to try OCR.

## Q2. Backup in demography: Vaupel & Yashin (1985), "The Deviant Dynamics of Death in Heterogeneous Populations", Sociological Methodology 15:179-211

### Takeaway
**Full text opened** (author-hosted PDF at the Max Planck Institute for Demographic Research). It states the mechanism directly: mean frailty among survivors falls over time "as death selectively removes the frailest members of the population". The opening paragraph also names "the unemployed find jobs" as an example of the same kind of exit process.

### Cited Findings
- Opened: the author-hosted PDF titled "The Deviant Dynamics of Death in Heterogeneous Populations", James W. Vaupel and Anatoli I. Yashin (IIASA, Duke University, USSR Academy of Sciences), pages numbered 179-211. — [MPIDR PDF](https://user.demogr.mpg.de/jwv/pdf/Vaupel-SociologicalMethodology-15-1985.pdf)
- p. 186: "Therefore, as might be expected, the mean relative risk declines in time as death selectively removes the frailest members of the population." (The key phrase was confirmed twice. In the paper, "relative risk" z is the individual's frailty.) — [MPIDR PDF](https://user.demogr.mpg.de/jwv/pdf/Vaupel-SociologicalMethodology-15-1985.pdf)
- p. 185, on the case where each individual's frailty stays fixed for life: "the only factor operating to change z̄(a) is the higher mortality of individuals at higher levels of relative risk; thus this pure case most clearly reveals the effects of differential selection and the survival of the fittest." (The final clause was confirmed twice. Corrected 2026-12-05: the source has z with a bar, the mean relative risk among survivors; without the bar, z is one individual's relative risk in that chapter.) — [MPIDR PDF](https://user.demogr.mpg.de/jwv/pdf/Vaupel-SociologicalMethodology-15-1985.pdf)
- p. 188, two-group example: z̄(a) (z with a bar, corrected 2026-12-05) "will start at a value of 1 when a is zero and will fall off to a value of z1 as the individuals at relative risk z2 die off at a relatively rapid rate." (Returned in one fetch only.) — [MPIDR PDF](https://user.demogr.mpg.de/jwv/pdf/Vaupel-SociologicalMethodology-15-1985.pdf)
- Opening paragraph, which generalises beyond death: "The simplest kind of life-cycle process involves one transition that leads to exit. ... the healthy fall ill, the unemployed find jobs, ... In many such collections or populations, some units are more likely to make the transition than others." It is on **p. 180**: p. 179 is the title page and has no body text. The part after the second ellipsis ("In many such collections...") opens the second paragraph. (Corrected 2026-12-05; the page was uncertain before.) — [MPIDR PDF](https://user.demogr.mpg.de/jwv/pdf/Vaupel-SociologicalMethodology-15-1985.pdf)
- The chapter also cites labor-mobility work: Blumen, Kogan and McCarthy (1955) on "movers" and "stayers", and a 1954 study of the "rate of wastage" in labor turnover (pp. 180-181). — [MPIDR PDF](https://user.demogr.mpg.de/jwv/pdf/Vaupel-SociologicalMethodology-15-1985.pdf)
- Venue: the pages have running heads, which give the authors' names and a short title, but none names the volume (corrected 2026-12-05; confirmed the same day from the Crossref record, DOI 10.2307/270850: Sociological Methodology, volume 15, 1985, first page 179). The page range 179-211 and the author's filename ("SociologicalMethodology-15-1985") point to Sociological Methodology vol. 15 (1985). Scholars@Duke lists only the earlier IIASA Research Report RR-83-1 (1983) version. — [Scholars@Duke](https://scholars.duke.edu/publication/803764); IIASA working paper WP-82-047 also exists — [IIASA record](https://pure.iiasa.ac.at/id/eprint/1969/)

BibTeX (full text read; venue inferred as described above, DOI not verified so omitted):
```bibtex
@article{vaupel1985deviant,
  author  = {Vaupel, James W. and Yashin, Anatoli I.},
  title   = {The Deviant Dynamics of Death in Heterogeneous Populations},
  journal = {Sociological Methodology},
  volume  = {15},
  pages   = {179--211},
  year    = {1985}
}
```

### Inferences
- Match to our use: it matches directly on the trait. The survivors' mean frailty differs from the starting cohort's (it falls) because high-hazard members exit first. That is our mechanism with "poached" in place of "dies" and quality in place of frailty. The direction is reversed in wording only: in our model the high-quality candidates have the high hazard, so the survivors are weaker.

### Gaps
- Vaupel & Yashin (1985), "Heterogeneity's Ruses", The American Statistician 39(3):176-185 (JSTOR 2683925): the Berkeley mirror returned only the JSTOR cover page, and the IIASA repository blocked the fetch with a bot check. **Bibliographic record only.** — [Berkeley mirror](https://u.demog.berkeley.edu/~jrw/Biblio/Eprints/%20T-V/vaupel.yashin.1985.pdf)
- Lancaster (1979) and Heckman & Singer (1984) were not attempted, because better options were found first.

## Q3. Labor/hiring context: Jarosch & Pilossoph (2019), REStud 86(4):1631-1665

### Takeaway
**Full text opened** (NBER Working Paper 24200, Jan 2018, the pre-publication version; characters 0 to 100,000 of about 118,000 were read, covering the main text). This is the closest match to hiring. Higher types leave unemployment faster, so the long-term unemployed are selected from low types; this is named "dynamic selection", and employers use duration as a signal of ability.

### Cited Findings
- Published version: Review of Economic Studies 86(4):1631-1665, 2019, DOI 10.1093/restud/rdy055; working paper DOI 10.3386/w24200. — [NBER page](https://www.nber.org/papers/w24200)
- p. 1: "low ability workers are more likely to be long term unemployed and duration contains information about a worker's ability." (Confirmed twice.) — [NBER WP PDF](https://nber.org/system/files/working_papers/w24200/w24200.pdf)
- p. 1, footnote 2: "This selection into long term unemployment is known as dynamic selection." — [NBER WP PDF](https://nber.org/system/files/working_papers/w24200/w24200.pdf)
- p. 10: "the pool of unemployed workers changes its composition along dimensions relevant to employers as duration progresses" (an excerpt of a longer sentence). — [NBER WP PDF](https://nber.org/system/files/working_papers/w24200/w24200.pdf)
- p. 11: "Our framework gives rise to discrimination against unemployment duration as a simple consequence of dynamic selection." (Confirmed twice.) The next text (paraphrased by the tool), which runs onto p. 12, says higher types are acceptable to more employers, so they exit faster. Page 6 states the point directly ("higher worker types x will exit unemployment faster") and is the better page to cite for it. (Corrected 2026-12-05.) — [NBER WP PDF](https://nber.org/system/files/working_papers/w24200/w24200.pdf)
- p. 20: "the long term unemployed are largely selected from low-x types, reflecting the dynamic selection process leading to the declining job finding and callback rates" (Confirmed twice.) — [NBER WP PDF](https://nber.org/system/files/working_papers/w24200/w24200.pdf)

BibTeX (full text of the working-paper version read; page numbers above are the working paper's, not the journal's):
```bibtex
@article{jarosch2019statistical,
  author  = {Jarosch, Gregor and Pilossoph, Laura},
  title   = {Statistical Discrimination and Duration Dependence in the Job Finding Rate},
  journal = {The Review of Economic Studies},
  volume  = {86},
  number  = {4},
  pages   = {1631--1665},
  year    = {2019},
  doi     = {10.1093/restud/rdy055},
  note    = {Read in the working-paper version: NBER Working Paper 24200 (2018)}
}
```

### Inferences
- Match to our use: it matches directly. The remaining pool (the long-term unemployed) is a selected group whose average unobserved type is lower than that of the inflow, because high types exit first. This is the same direction as ours: the good leave first and the remainder is weaker. Their exit is being hired; ours is being poached by a rival, which is the same event seen from the competing firm's side. Its employers learning from duration also parallels our survival-aware belief.

### Gaps
- The journal version's page numbers were not checked (paywalled). Cite the working paper's pages or give no page in the paper.
