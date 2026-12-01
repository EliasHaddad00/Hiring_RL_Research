# Review of the G4 verdicts (Dec 1, 2026)

Written by the assistant for the owner. Nothing registered was changed: `decision_rule.yaml`,
`hiring/decision.py`, `apply_decision_rule.py`, the scores and `PREREGISTRATION.md` are untouched.
Proposed wording below is for the owner to approve; none of it is in `PREREGISTRATION.md` yet.

## What was checked

- **The verdicts reproduce.** `apply_decision_rule.py` was run in memory (file writes blocked) on
  the scores of commit 696119a. Every verdict line, interval, p-value and plateau line is identical
  to the report of the local run (commit c180f04, not yet on origin when this was written).
- **The code against the 18 decided points.** Each choice in `decision_rule.yaml` is read and used
  as decided: interquartile mean, bootstrap over seeds and episodes, seeds of two actors unpaired,
  one verdict per actor, Bonferroni intervals (98.33%) for the three H2b comparisons only, H2a by
  interval, H1b at all six full-problem settings in percent, "grows" as every step up, H3 anchored
  at `h0_0`, H4a swapped on the best rule with "better" and an interval above zero, H4b against the
  survival-aware agent with the 95% target and an interval for speed.
- **No bug found** in the verdict code.
- Not checked: the scoring itself (`score_final.py`) was not rerun, and the PDF was not built (no
  LaTeX here; the ICML style host is not reachable from this machine).

## Verdict by verdict

| | Registered verdict | Correct as registered? | What a bare report would hide |
| --- | --- | --- | --- |
| H1a | Holds (96.33%) | Yes | Nothing. |
| H1b | Does not hold | Yes | It fails on both halves, each narrowly, and each through a reading fixed on Nov 25. Range: only the no-pressure setting is outside (92.24%); with `h0_levels` it would be in range. Growth: 9.04, 10.41, 10.57, 10.23 is not monotone; with `ends_interval` (+0.24 to +2.17) it would count as growing. The stricter readings were chosen on purpose; report the verdict and both facts. Using the price-directed rule at no pressure would give 92.6%, so the choice of comparator does not matter here. |
| H2a | Index: does not hold. Pooled, unrestricted: hold | Yes | Index: interval -0.0138 to -0.0062 crosses the margin 0.0127. Twelve seeds are at 98.2 to 99.4%, three (1004, 1006, 1014) at 95.4 to 96.3%. The mean (98.30%) passes the pre-tag gate mark; point 7 chose the interval. It is a reliability failure, and a different seed is weakest at each full-problem setting, so these are not "bad seeds". |
| H2b | Holds for all three | Yes, with a note | "Equivalent" counts as "holds" in the code (`h2b`, the `holds` mapping). That follows "equivalence takes precedence" and the plan's "a tie is a planned result", but it is the code's reading of "at least", not one of the 18 points. The unrestricted actor is below the rule with all 15 seeds (-0.044, interval excludes zero). The paper says "holds as a tie" and says this. |
| H3 | Does not hold | Yes | The reason is the anchor: "worse" at h0 = 0, not equivalent. "Increases with h0: yes" is literally right and is even the predicted sign of the trend, but the predicted picture (tie at zero, then the unrestricted actor pulls ahead) did not occur: the unrestricted actor never leads. I would not call it "the opposite direction"; I would say the anchor failed and the trend cannot be interpreted, because of training length (below). |
| H4a | Holds | Yes | Two things. (1) "Better" at h0 = 0.05 with a gain of +0.064 against a margin of 0.070: the gain is inside the margin, the interval is not wholly inside, so the rule says "better". Point 14's comment ("a gain inside the 2% margin does not count") reads differently to a quick reader. (2) Point 12 (swapped) decides the verdict: tuned separately, the price-directed gap is +0.011 (-0.006 to +0.029) at 0.05 and +0.048 (+0.036 to +0.060) at 0.10, both "equivalent". The paper reports both, as point 12 says. |
| H4b | Does not hold (payoff half met, speed half not) | Yes | The speed test is coarse: curves are evaluated every 150,000 steps and the 95% target is reached in the first fifth of training. "No evidence of a speed gain", not "evidence of none". |

**The H2b p-values and intervals are both right.** The t-test is one-sample, on the 15 seed means
against the rule's score, with the 10,000 episodes held fixed. The interval also redraws episodes.
The pooled actor's seeds are all above the rule on these episodes (mean +0.012, standard deviation
0.008), hence p < 0.001; redrawing episodes widens the interval to include zero. The interval is
the registered headline. The paper says in one sentence what each measures.

**No-pressure comparator.** The best rule is chosen on the tuning episodes, as it must be (choosing
it on the evaluation episodes would bias the comparison). The rules table therefore bolds the
two-interview rule (4.00) beside the price-directed rule (4.02). The table caption in the draft now
says what bold means.

## Proposed entry for PREREGISTRATION.md

This is not a deviation: no registered step was changed, and no rule attached a consequence to the
plateau test of the final runs. I suggest a new section after "Deviations", titled
**"Notes recorded after scoring (not deviations)"**, with this entry:

> - **Dec 1, 2026: verdicts on the index and unrestricted actors come from runs the plateau test
>   does not call flat.** The plateau test of the final runs (final model minus the model at 80% of
>   training, 15 seeds, 4,000 development episodes; `results/final/verdicts.txt`) returns
>   "changing" for the unrestricted actor at every full-problem setting (+0.028 to +0.073) and for
>   the index actor at no pressure and at h0 = 0.02, 0.05 and 0.10 with the survival-aware estimate
>   (+0.017 to +0.029). It returns "inconclusive" for the index actor at h0 = 0, in the calibrated
>   scenario and on the small instance, and for the pooled actor in the calibrated scenario, and
>   "flat" for everything else. Nothing registered was departed from: the lengths were fixed on
>   Nov 15 and 16 by the 3-to-10-million comparison (index) and the doubling test (unrestricted,
>   pooled), both at the primary setting on tuning seeds, and the 80% test was registered as a
>   description. No run was extended, rerun or rescored, and no verdict was changed. What follows
>   for the verdicts:
>   1. Every verdict on the index and the unrestricted actor (H2a, H2b, H3, H4b) is a verdict at
>      the registered training length, not at convergence.
>   2. H3 compares an actor trained for 3 million steps with one trained for 10 million. The
>      unrestricted actor was changing most (+0.073) at h0 = 0, where its deficit to the index
>      actor is largest (-0.107). The H3 differences and their trend cannot be separated from
>      training length.
>   3. The falling learning rate can by itself produce a late gain. But the pooled actor has the
>      unrestricted actor's hyperparameters and length and is flat, so the schedule is not the
>      whole explanation.
>   4. Evidence from doubling the length exists at h0 = 0.05 only.
>
>   The paper states this in the results, the failure analysis and the limitations. Any longer run
>   made to look into it is exploratory and replaces no registered result.
> - **Dec 1, 2026: exploratory comparisons.** `experiments/scripts/exploratory_after_scoring.py`
>   was written after the verdicts were seen. Its output (`results/final/exploratory.txt`) is
>   labelled exploratory wherever it is quoted: every actor against the best rule at every
>   setting, pooled against index and unrestricted against pooled, the price-directed rule tuned
>   separately for each estimate, and the mistakes of the three weak index seeds.

## Other points

- **CLAUDE.md is stale in one line**: "Tuned (40 configurations) it is the best rule at every
  setting". The registered best rule at no pressure is the two-interview rule (chosen on the tuning
  episodes, 4.049); on the evaluation episodes the price-directed rule is highest at every setting.
  Suggested: "the best rule at every setting with pressure; at no pressure the registered best
  rule is up to two interviews". Left for the owner's local commit, which already edits CLAUDE.md.
- **Ablation table**: mean and range of three seeds, no interval. I would not add one: three seeds
  cannot carry a seed-level interval, and three seeds is what was registered. The draft caption
  says "a range, not an interval", and the text says only the 0.99 discount is clear.
- **Exploratory findings worth the owner's eye** (`results/final/exploratory.txt`):
  - Only the pooled actor ties the best rule at every setting (and is above it at no pressure,
    +0.064). The index actor is worse at h0 = 0 (-0.084) and calibrated (-0.032); the unrestricted
    actor is worse at four settings. PPO was tuned at h0 = 0.05 only.
  - Unrestricted minus pooled (same hyperparameters, same length): -0.19 at h0 = 0 to -0.025 at
    0.10. Pooled minus index: +0.086 at h0 = 0, shrinking to +0.007 at 0.10.
  - The three weak index seeds on the small instance lose 1.8% of the optimum to missed interviews
    and 1.0% to unneeded ones (the other twelve: 0.2% and 0.1%).

## Page count

Not built. By word count the body grew from about 4,500 to about 5,660 words; if the Nov 30 body
was 5.9 pages, the draft is near 7 pages against a limit of 5. Cuts that keep everything the
grading asks for, in the order I would take them:

1. Protocol section: move "Equal tuning budgets", "Final runs and ablations" and "Known-answer
   tests and departures" to the supplement (detailed methodology), keeping two sentences. About
   0.4 page.
2. Yardsticks: move the derivation of the bound (the equation and the paragraph after it) to the
   supplement, keeping the statement of the bound and its looseness. About 0.3 page.
3. Tuning table to the supplement, its two sentences stay. About 0.15 page.
4. Related work: the novelty paragraph to three sentences, the search record to the supplement.
   About 0.15 page.
5. The estimate table (Table 2) into two sentences of text. About 0.15 page.
6. Introduction: drop the contribution list or the research-question list (the protocol restates
   the hypotheses). About 0.15 page.
7. Limitations: the calibrated-scenario sentences to one. About 0.1 page.
8. Results: the "what the agents do differently" paragraph and the conjecture paragraph can each
   lose a sentence; the convergence paragraph should stay whole.

Never cut: learning curves, the main table, the ablation table, the failure analysis, the plateau
statement.
