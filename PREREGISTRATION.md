# Pre-registration: hiring as a race against poaching

**Status: TAGGED Nov 21, 2026 (git tag `preregistration`), with the owner's yes, before any final
seed was run.** Written Nov 12, 2026 for gate G1 and revised until the tag; binding from the tag on. Every value that was
a planning default is now marked *(final, Nov 20)* with what fixed it. After the tag,
anything not in this file is labelled exploratory, and changes are recorded under Deviations.

## Hypotheses

| | Hypothesis |
| --- | --- |
| H1a | On the exact small instance, the best tuned rule reaches at least 95% *(final, Nov 20: kept as written on Nov 12, before any rule was scored on the small instance)* of the exact optimum. |
| H1b | On the full problem, the best tuned rule reaches 85 to 91% of the Lagrangian upper bound, and the shortfall grows with the poaching level h0. |
| H2a | PPO's mean payoff is within 2% of the exact optimum on the small instance. |
| H2b | On the full problem, PPO's mean payoff is at least that of the best tuned rule. |
| H3 | The payoff of the unrestricted agent minus the index-structured agent is within the 2% margin at h0 = 0 and increases with h0. |
| H4a | Inside a fixed rule, replacing the naive estimate by the survival-aware estimate changes decisions on a measurable share of candidate-days and raises payoff at h0 = 0.05 and above. |
| H4b | For PPO with days waited in the observation, the two estimates give final payoffs within 2%, and the survival-aware agent reaches a given payoff in fewer steps. |

## Primary metric and comparison

- **Metric.** Mean unshaped payoff (sum of hired quality minus interview costs) over the 10,000
  evaluation episodes. Reported for every policy, also when training uses reward shaping.
- **Unit of analysis.** The training seed; each seed's score is its 10,000-episode mean.
- **Primary comparison.** PPO against the best tuned rule at the primary setting, stress scenario
  with h0 = 0.05 *(final, Nov 20: rules and PPO were tuned at this setting)*, paired on the same evaluation episodes.
- **How a PPO agent is scored** *(decided Nov 14)*. The action mask is always passed and the agent
  takes its most probable valid action (greedy). The evaluation callback that draws the training
  curves uses the same setting, so curves and final scores measure the same thing. The score with
  sampled actions is reported beside it and is not used for any verdict.
- **Reference points.** Random valid policy, best tuned rule, exact optimum under the
  automatic-drop rule (small instance), Lagrangian upper bound (full problem).

## Decision rule

Take the 95% interval of the mean paired difference and a margin of 2% *(final, Nov 20: unchanged since Nov 12 and used in every gate check)* of the
comparator's payoff. Interval entirely inside the margin: **equivalent**. Otherwise, entirely above
zero: **better**; entirely below zero: **worse**. Anything else: **inconclusive**, reported as such.
Equivalence takes precedence. Statistics: interquartile mean with bootstrap 95% intervals over
seeds, the interval on the paired difference as the headline, Welch's t-test alongside, and a
multiplicity correction over the primary comparisons.

## Seeds (experiments/configs/seeds.yaml)

| Pool | Seeds | Use |
| --- | --- | --- |
| Tuning training seeds | 101, 102, 103 (3 per configuration; *final, Nov 20: the tuning was run with them*) | Scoring PPO configurations |
| Final training seeds | 1001 to 1015 (15 per condition; 10 is the floor) | Final runs only |
| Tuning episodes | 2,000,000 to 2,003,999 (4,000) | Fitting rules; scoring configurations |
| Evaluation episodes | 3,000,000 to 3,009,999 (10,000) | Final paired evaluation only |
| Development episodes | 1,000,000 to 1,099,999 | Tests and gate checks; never reported as results |

No choice is made on the final training seeds or the evaluation episodes. **No seed is dropped.**

## Budgets

- **Tuning.** 40 configurations *(final, Nov 20: the searches were run with this budget)* for each rule and each PPO architecture; PPO never
  gets less than the rules. *(Nov 20)* A threshold rule family is in addition scored at the best
  vector of each family it contains, up to 3 evaluations; the price-directed rule gets none (see
  "Checks triggered before the tag").
- **One PPO configuration** *(decided Nov 15)*. Seeded random search over the ranges of the research
  plan, 40 configurations per architecture; configuration 1 is the starting values, as for the rules.
  Each configuration is trained with tuning seeds 101 to 103 for 30% of that architecture's final
  training length (the same fraction for every architecture) and scored as the mean of the three
  seeds. The five best are then trained at full length with the same seeds, and the winner is picked
  among those five. No search library is used. The same 40 sampled configurations are used for every
  architecture, so a difference between architectures cannot come from one drawing luckier
  settings. Every run is scored once, with greedy actions, on the 4,000 tuning episodes the rules
  were tuned on. *Departure from the research plan:* the plan tunes at the primary setting and on
  the small instance; we tune at the primary setting (h0 = 0.05) only, because every architecture
  already reaches 98.9 to 99.3% of the small-instance optimum with the starting values. The
  small-instance check is rerun on the tuned winners instead. Search-stage models are kept locally
  and not committed; the 15 full-length finalist models are committed
  (`experiments/scripts/tune_ppo.py`, results in `results/g3/`).
- **One rule configuration** *(decided Nov 14)* is one full parameter vector of a rule family, scored
  on all 4,000 tuning episodes. Each rule family gets 40 per estimate (naive, survival-aware) and
  per setting. Configuration 1 is the earlier tuned vector (`results/g1/v3_fullprec.json`) where one
  exists; the rest come from a seeded local search.
- **Robustness search for the rules** *(decided Nov 14)*. At the primary setting every rule family
  also gets a 360-evaluation search, with both estimates, on the tuning episodes. If the best rule
  gains more than the 2% margin over its 40-configuration score, this is reported and the stronger
  rule becomes the comparator.
- **Training length** *(decided Nov 15)*. 3 million steps for the index actor and 10 million for
  the unrestricted actor. Rule set in advance: if the index actor gained under 0.01 from 3 to 10
  million steps at the primary setting, use 3 and 10 million; otherwise 10 million for every actor.
  Measured on tuning seeds 101 to 103 and 4,000 development episodes
  (`results/g2/stress_10m_scores.txt`): index +0.006 (interval -0.010 to +0.021, episode noise
  only), unrestricted +0.022 (+0.008 to +0.037). The index actor reaches its 3-million-step score
  by about 1.5 million steps. The unrestricted actor is not shown to be flat at 10 million steps
  (plateau test: inconclusive), so "twice past the plateau" is established for neither actor by the
  plateau test; the final runs repeat that test with 15 seeds. The pooled variant *(decided Nov 15)*:
  10 million steps. Without pressure it was 0.14 below the best rule at 3 million steps (seed 101)
  and within 0.04 at 10 million (seeds 101 to 103); at the primary setting it scores 3.575 to 3.585
  at 10 million (`results/g2/extra_runs.txt`). **Doubling test** *(decided Nov 15)*: the saved-model
  plateau test cannot separate "still learning" from "settling as the learning rate falls to zero",
  so for the unrestricted and pooled actors the plateau evidence is the gain from 10 to 20 million
  steps at the primary setting, seeds 101 to 103, on 4,000 development episodes. If its 95% interval
  lies inside +-1% of the payoff, 10 million steps stand; if not, the gain and the cost of 20 million
  are reported before the length is fixed. This is the test the index actor passed between 3 and 10
  million steps. The 80% model test is reported beside it as a description only.
  *Result (Nov 16, `results/g2/doubling.txt`):* unrestricted +0.011 (interval -0.008 to +0.030),
  pooled +0.001 (-0.022 to +0.023); both inside the band of about +-0.036, so both are flat and 10
  million steps stand. For description: the 80% model test on the 20-million-step runs gives
  unrestricted +0.015 (flat) and pooled +0.023 (inconclusive); the models at 16 of 20 million steps
  score at or below the finished 10-million-step models, which is what settling under a falling
  learning rate would look like. Earlier text, superseded by the lengths above: 3 million steps per run, then reset to at least twice the point where the curves flatten. Plateau test *(wording fixed Nov 15)*: a curve is flat if the 95%
  interval of the change in interquartile mean over the last 20% of training lies inside +-1% of the
  final payoff. An interval that reaches outside that band is reported as "inconclusive" (if it
  contains zero) or "changing" (if it does not), never as flat. The change is the last evaluation
  minus the evaluation at 80% of training, paired by episode; the interval is a bootstrap over runs
  and episodes (`experiments/scripts/check_plateau.py`). *Measurement changed Nov 15, rule
  unchanged:* every run saves its model at 80% of training (`model_80.zip`); the change is the
  final model minus that model, both scored on the same 4,000 development episodes
  (`check_plateau_checkpoints.py`), instead of on the 300 curve episodes. Reason: with 300 episodes
  the interval was wider than the band (about +-0.06 against +-0.035 with three seeds), so the test
  could not return "flat". The curve keeps 300 episodes per evaluation. Runs made before this
  change have no 80% model and keep the curve-based test.
- **Logged for every run.** Evaluation payoff, policy loss, value loss, entropy, approximate KL,
  clip fraction.

## Settings

Exact small instance; stress with no pressure (h0 = 0, no acceptance decay); stress at h0 = 0, 0.02,
0.05 (primary), 0.10; calibrated scenario; optional: stress at h0 = 0.05 with one interview per day.
Calibrated scenario *(decided Nov 14; frozen Nov 15)*: as stress,
with acceptance 0.80 x exp(-0.003 x days), h0 = 0.02, interview noise 2.2 and resume noise 2.4
(base acceptance was 0.85 until Nov 14; see "Changes before the tag").
Realised acceptance under the best tuned rule on the tuning episodes is reported against the
76 to 84% benchmark before the file is frozen. Result: 79.3% at base acceptance 0.80
(`results/g2/calibrated_check.txt`); the scenario is frozen with these values.
Rule form *(decided Nov 14, revised the same day; see "Changes before the tag")*: every threshold
rule, with either estimate, offers to anyone with a positive estimate on the last day. The
price-directed rule's naive version uses its own tables, solved
under the naive belief (tonight's loss risk averaged over that belief), and is tuned separately.
Simulator conventions are those in `experiments/hiring/env.py` (strict offer-then-interview phases,
interview results visible next morning, 3 interviews per candidate, 10 slots *(final: decided Nov 15, confirmed Nov 20)*,
last-day interviews masked, automatic drop on the small instance).

## Planned ablations

Must run: one-at-a-time sweeps of discount, entropy coefficient, learning rate and rollout size
(three seeds each); naive versus survival-aware estimate; pooled variant; reward shaping on or off;
end-day logit from global features versus a pooled summary.
Optional, only if gate G3 is met on time: masking versus an invalid-action penalty; network width;
20 slots; posterior-mean reward; wrong assumed h0; one interview per day.
The runs for the must-run items, with their seeds, are under "Final run list".

## Final run list (written Nov 21, from the owner's decisions of Nov 20)

Every run uses the frozen configuration of its actor (`experiments/configs/ppo_final_<actor>.yaml`:
unrestricted 8, index 18, pooled 8) and final training seeds 1001 to 1015. The list is
`experiments/configs/final_runs.yaml`; `experiments/scripts/final_runs.py --list` prints this
table and `--launch` runs it. Setting names: `small` = exact small instance, `none` = no pressure,
`h0_x` = stress at that h0, `calibrated` = calibrated scenario.

**Main runs.** Three actors at every setting, with the survival-aware estimate in the observation
(the estimate used in tuning). **H4b arm.** The same three actors at h0 = 0.05 only, with the naive
estimate; no other setting gets a naive-estimate PPO run.

| Group | Setting | Estimate | Actor | Steps | Seeds | Runs | Run-hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| primary | h0_0.05 | survival | index | 3 million | 1001 to 1015 | 15 | 18 |
| primary | h0_0.05 | survival | unrestricted | 10 million | 1001 to 1015 | 15 | 30 |
| primary | h0_0.05 | survival | pooled | 10 million | 1001 to 1015 | 15 | 68 |
| belief arm (H4b) | h0_0.05 | naive | index | 3 million | 1001 to 1015 | 15 | 18 |
| belief arm (H4b) | h0_0.05 | naive | unrestricted | 10 million | 1001 to 1015 | 15 | 30 |
| belief arm (H4b) | h0_0.05 | naive | pooled | 10 million | 1001 to 1015 | 15 | 68 |
| other settings | small | survival | index | 3 million | 1001 to 1015 | 15 | 6 |
| other settings | small | survival | unrestricted | 10 million | 1001 to 1015 | 15 | 21 |
| other settings | small | survival | pooled | 10 million | 1001 to 1015 | 15 | 34 |
| other settings | none | survival | index | 3 million | 1001 to 1015 | 15 | 18 |
| other settings | none | survival | unrestricted | 10 million | 1001 to 1015 | 15 | 30 |
| other settings | none | survival | pooled | 10 million | 1001 to 1015 | 15 | 68 |
| other settings | h0_0 | survival | index | 3 million | 1001 to 1015 | 15 | 18 |
| other settings | h0_0 | survival | unrestricted | 10 million | 1001 to 1015 | 15 | 30 |
| other settings | h0_0 | survival | pooled | 10 million | 1001 to 1015 | 15 | 68 |
| other settings | h0_0.02 | survival | index | 3 million | 1001 to 1015 | 15 | 18 |
| other settings | h0_0.02 | survival | unrestricted | 10 million | 1001 to 1015 | 15 | 30 |
| other settings | h0_0.02 | survival | pooled | 10 million | 1001 to 1015 | 15 | 68 |
| other settings | h0_0.10 | survival | index | 3 million | 1001 to 1015 | 15 | 18 |
| other settings | h0_0.10 | survival | unrestricted | 10 million | 1001 to 1015 | 15 | 30 |
| other settings | h0_0.10 | survival | pooled | 10 million | 1001 to 1015 | 15 | 68 |
| other settings | calibrated | survival | index | 3 million | 1001 to 1015 | 15 | 18 |
| other settings | calibrated | survival | unrestricted | 10 million | 1001 to 1015 | 15 | 30 |
| other settings | calibrated | survival | pooled | 10 million | 1001 to 1015 | 15 | 68 |

Total: 360 runs, 870 run-hours; with 6 runs at a time about 145 hours (6.0 days) of machine time. An estimate from the tuning runs' times.
The hours per run are the measured times of the same configurations on tuning seeds: index 1.20,
unrestricted 1.97, pooled 4.54 on the full problem (`results/g3/ppo_tuning/finals`); 0.40, 1.39,
2.25 on the small instance (`results/g3/small_check`). The first two full-problem times were
measured with about 12 runs on the machine and the others with 6, so the total leans high.

**Machine time (decided by the owner, Nov 21).** The estimate is above the owner's line of about
4 days. The owner chose to run the full list of 360 runs, with this rule fixed before the tag:
if the main runs are not finished by the end of Dec 4, any setting not yet started then is run
with seeds 1001 to 1010 only, and this is reported as a deviation. The cutoff is a date; it is
never a look at results. The primary setting and the H4b arm always get all 15 seeds, and the H4b
arm is second in the launch order so that the rule cannot touch it. A setting counts as started
when its first run has been launched; its seed list is written to `seeds.json` in its folder at
that moment and is not changed afterwards (`block_seeds` in `final_runs.py`).

**Must-run ablations (accepted by the owner as written, Nov 21).** Two items of the list under
"Planned ablations" are already in the table: naive versus survival-aware estimate (the H4b arm)
and the pooled variant (the pooled actor). The other three are these runs:

| Ablation | Proposed runs | Seeds | Runs | Run-hours |
| --- | --- | --- | --- | --- |
| Sweeps, one value changed at a time from the frozen index configuration, h0 = 0.05: discount 0.99 and 0.999 (frozen 1.0); entropy coefficient one third and three times the frozen value; learning rate one third and three times; rollout size 256 and 1024 (frozen 512) | index actor, 8 arms | 1001 to 1003 | 24 | 29 |
| Reward shaping on (potential-based; off is the main run) | index actor, h0 = 0.05 | 1001 to 1003 | 3 | 4 |
| End-day logit from the other source (global features or pooled summary; the main run has one) | index actor, h0 = 0.05 | 1001 to 1003 | 3 | 4 |

The unchanged arm of each ablation is the main run with the same seed. In total: 30 runs, about
36 run-hours, about 6 hours of machine time.

**Definitions of the two ablations that need new code (written Nov 21, before the tag).** Both
stay must-run (owner, Nov 21). Their code and tests may be written after the launch, while the
main runs train; no ablation run starts before its tests pass.

- *Reward shaping.* The research plan fixes the form: a potential equal to "a simple estimate of
  the pool's value", zero in the terminal state, with the same discount as PPO. It gives no
  formula. The formula below was proposed by the assistant and **accepted by the owner as written
  on Nov 21, 2026**. Let k be the number of roles still open, and let m_i be the estimate of
  candidate i that the agent is shown (the survival-aware estimate, in the same units as the
  reward), for every candidate now in the pool, shown in a slot or not. Then

      Phi(s) = sum of max(m_i, 0) over the k candidates with the highest m_i   (all of them if fewer than k)
      Phi(s) = 0 in every terminal state (all roles filled, or the end of the last day)

  and the reward used in training is r' = r + gamma x Phi(s') - Phi(s), with r the unshaped
  reward (quality of an accepted hire, minus the interview cost), s and s' the states before and
  after the action, and gamma the discount of the frozen index configuration (1.0). Shaping is
  applied in training only. Curves, evaluations and every reported number use the unshaped
  return. With gamma = 1 the shaped return of every episode equals the unshaped return minus
  Phi of the first state, which is a test the code must pass.
- *End-day logit.* The research plan names the two sources (global features, or a pooled summary)
  and no more. In the main run (index actor) the end-day logit is computed from the global
  features only: days left, roles left, interview slots left today, pool size, and whether offers
  are still open today (the `end_body` of `IndexExtractor` in `hiring/policies.py`). The variant below is the assistant's
  reading of "from a pooled summary", **accepted by the owner as written on Nov 21, 2026**. In the variant the
  end-day logit is computed from the global features together with the pool summary of the pooled
  actor: the mean, over the candidates present, of a learned embedding of (candidate features,
  global features), plus the number present divided by the number of slots (`PooledExtractor`).
  Nothing else changes: the interview and offer logits of each candidate still come from that
  candidate's own features and the global features only, and the critic, the hyperparameters and
  the training length are those of the frozen index configuration. The variant therefore sits
  between the index actor and the pooled actor: pool awareness in the decision to end the day
  only.

**Model storage (decided Nov 20).** Final-run models (`model.zip`, `model_80.zip`) are not put in
git: `results/final/**/model*.zip` is in `.gitignore`, the files stay in `results/final/` on the
training machine and are attached to a GitHub Release afterwards. Everything else in a run folder
is committed: `run.json`, `progress.csv`, `evaluations.npz`, `log.txt`, and the per-episode
payoffs once the run is evaluated. The finalist models already in git stay.

**Launch order (decided Nov 20; H4b arm moved to second by the owner, Nov 21).** Primary setting
(h0 = 0.05) first, then the H4b arm, then the other settings in the order of the table, then the
ablations. Six runs at a time: every chosen
configuration has width 256, and the machine ran out of memory with 12 during tuning. A finished
run (one with `run.json`) is never rerun; a stopped launch continues where it was.

**Not before the owner says so.** The tag does not unlock anything: the evaluation episodes and
seeds 1001 to 1015 stay locked until the owner gives the word after the tag.

## Known-answer tests

Exact small instance (PPO within 2% of the optimum, measured by the exact value of the greedy
policy: a backward pass over every state, with no sampling, must give at least 0.62067, which is
98% of 0.63333 (`experiments/scripts/exact_values.py`; decided Nov 15). The paired interval on
40,000 development episodes, PPO minus the exact optimal policy with its lower end above -0.0127,
is reported beside it as a cross-check; it was the pass rule from Nov 14 to Nov 15 and failed two
agents on episode noise alone); degenerate regimes (zero interview cost, zero
interview noise, no pressure, very high hazard); imitation of the exact optimal policy by each
architecture; a standard reference task (CartPole); simulator statistics (arrival, acceptance,
departure rates); upper bound at least as large as every evaluated policy at every setting.

## Checks triggered before the tag

- **Interview cap (Nov 14).** The rule "if more than 5% of hired candidates reach the cap of 3
  interviews, rerun with a cap of 6" fired for the untuned price-directed rule: 18.8%, 12.8% and
  5.7% of hires at h0 = 0, 0.02 and 0.05. Rerun with a cap of 6 on the same 4,000 development
  episodes: payoff changes by at most 0.008 (the 2% margin is about 0.07) and the upper bound by
  at most 0.001 (`results/g2/price_rule.txt`, `results/g2/bounds.txt`). Decision: the cap stays
  at 3. The check is repeated once on a trained full-problem PPO agent, which may use interviews
  differently from the rule.
- **Interview cap, trained agent (decided Nov 20).** The repeat on a trained agent: unrestricted
  actor, no pressure, 10 million steps, seed 101, 12.5% of hires at the cap of 3. An agent trained
  with a cap of 6 scores 3.916 against 3.971 with a cap of 3: -0.055, interval -0.078 to -0.032,
  4,000 development episodes, no hire at its cap (`results/g2/cap6_check.txt`). This is outside the
  0.02 closing rule, in the direction where a higher cap does not help. One seed each, so the
  difference includes training luck. Decision (owner): the cap stays at 3; the result is recorded
  as a finding.
- **PPO tuning ranges (decided Nov 20).** The plan widens a range whose best value sits on its
  edge. In the 30%-length search this fires for every actor (`results/g3/ppo_tuning_search.txt`),
  and the only edge that clearly wins is a discount of 1.0, which cannot be widened. Decision
  (owner): no widening on the search, with one condition: if the configuration chosen for an actor
  after the full-length runs has a value on the edge of a range that can be widened, the question
  is reopened for that actor before the configurations are frozen.
- **PPO tuning ranges, reopened and closed (decided Nov 20).** The condition fired: the best
  full-length configuration of every actor has values on an edge that can be widened
  (unrestricted and pooled 8: 10 epochs, clip 0.1, width 256; index 18: batch 64, width 256).
  Decision (owner): no widening. Reason: across the 40 search configurations the edge values do
  not win. Median search score by value (`results/g3/search_medians.txt`, from
  `experiments/scripts/search_medians.py`; unrestricted / index / pooled):

  | Value on an edge | Its median | Compared with | Its median |
  | --- | --- | --- | --- |
  | Width 256 | 3.456 / 3.361 / 3.526 | Width 128 | 3.485 / 3.417 / 3.548 |
  | Batch 64 | 3.461 / 3.437 / 3.523 | Batch 256 | 3.484 / 3.498 / 3.551 |
  | Clip 0.1 | 3.460 / 3.283 / 3.516 | Clip 0.2 | 3.459 / 3.464 / 3.539 |
  | 10 epochs | 3.426 / 3.435 / 3.508 | 4 epochs | 3.443 / 3.347 / 3.523 |

  Width 128 beats 256 and batch 256 beats 64 for every actor. Clip 0.1 is below 0.2 for the index
  and pooled actors and level with it for the unrestricted actor (+0.001). Ten epochs help only
  the index actor. The top finalists are tied within noise: pooled 8, 10 and 30 within 0.0011,
  index 18, 29 and 1 within 0.0045, against a seed-to-seed standard deviation of about 0.016
  within a configuration. This is a descriptive check, not a controlled test: every configuration
  changes all hyperparameters at once, so a value's median also reflects what it was drawn with.
- **Chosen configurations (decided Nov 20).** By the rule under "Budgets" (best mean over seeds
  101 to 103 among the five full-length finalists, `results/g3/ppo_tuning_finals.txt`):
  unrestricted 8 (3.535), index 18 (3.573), pooled 8 (3.586); the tuned rule scores 3.594 on the
  same tuning episodes. Frozen in `experiments/configs/ppo_final_<actor>.yaml`.
- **Small-instance check on the chosen configurations (rule written Nov 20, before the runs;
  the pass rule on the mean of the three seeds confirmed by the owner, Nov 21).**
  Each chosen configuration is trained on the small instance with seeds 101 to 103 at its own
  length (index 3 million steps, unrestricted and pooled 10 million) and scored by the exact
  value of its greedy policy (`exact_values.py`). Pass mark as before: at least 0.62067 (98% of
  0.63333). A configuration passes if the mean of its three exact values reaches the mark (a
  configuration's score is its mean over seeds everywhere else in this file); all three values
  are reported, and a single seed below the mark is reported to the owner. Fallback, fixed before running: if a
  chosen configuration fails, the next-ranked finalist of that actor that passes is used instead,
  and the owner is told before anything else is done.
  **Result (Nov 21): all three pass; the fallback did not fire.** Every one of the nine runs is
  above the mark (`results/g3/small_check_exact_values.txt`, runs in `results/g3/small_check/`):

  | Actor (configuration) | Seed 101 | Seed 102 | Seed 103 | Mean | Share of the optimum |
  | --- | --- | --- | --- | --- | --- |
  | Index (18) | 0.62548 | 0.62733 | 0.62879 | 0.62720 | 99.03% |
  | Unrestricted (8) | 0.62758 | 0.62929 | 0.62927 | 0.62871 | 99.27% |
  | Pooled (8) | 0.63013 | 0.63041 | 0.62864 | 0.62972 | 99.43% |

  Tuning seeds: a gate check, not a reported result.
- **Rule search misses contained rules (found and fixed Nov 20).** Each threshold
  family contains the narrower ones (one interview with interviews off is the falling bar; a
  falling bar with no fall is the static rule), so its best score cannot be lower. The local
  search starts from the earlier tuned vector and does not always reach those regions. With 40
  configurations a wider family scored below a family it contains in 8 of 48 threshold searches
  (calibrated: 3; h0 = 0.02: 1; h0 = 0.10: 4); with 360 configurations in 3 of the 8 calibrated
  threshold searches, the largest being the naive one-interview rule at 2.018 against the naive
  static rule at 2.129. Checked directly: the naive one-interview and falling-bar rules with the
  extra feature switched off score exactly the static rule's 2.129 on the 4,000 tuning episodes.
  - *Fix (owner's decision).* After its search, every threshold family is also scored at the best
    vector of each family it contains, at every setting and for both estimates, and keeps the best
    (`hiring/tuning.py`, `seed_contained`; a test requires identical per-episode payoffs from a
    rule and the same rule written as a wider family). This adds up to 3 evaluations beyond the 40
    (or 360) of a threshold search. The price-directed rule, the rule PPO is compared with, gets
    none, so PPO's 40 configurations are not fewer than its comparator's.
  - *Effect.* 8 of the 60 searches at 40 configurations and 3 of the 20 at 360 rose; none fell;
    no wider family is below a contained one any more. The best rule and its score are unchanged
    at every setting (`results/g2/tuning_40.txt`, `tuning_360.txt`, `g2_check.txt`: no problems).
  - *The earlier calibrated gaps were overstated.* Survival-aware minus naive estimate, paired,
    4,000 development episodes, 360 configurations (`results/g2/robustness_calibrated.txt`):

    | Family | Before the fix | After the fix (95% interval) |
    | --- | --- | --- |
    | Static | +0.038 | +0.038 (+0.009 to +0.067) |
    | Falling bar | +0.243 | +0.097 (+0.057 to +0.136) |
    | One interview | +0.319 | +0.192 (+0.143 to +0.241) |
    | Up to two interviews | +0.105 | +0.120 (+0.085 to +0.155) |
    | Price-directed | +0.052 | +0.052 (+0.021 to +0.084) |

    The +0.243 and +0.319 were overstated because the naive searches for those two families had
    not reached the static rule they contain: their naive scores were too low, not their
    survival-aware scores too high. The two-interview gap rose slightly because its
    survival-aware search had not reached the one-interview rule. After the fix the naive
    falling-bar and one-interview rules are the static rule (no fall, no interviews).
  - *Slot view.* The one firing of the 0.02 stop rule (naive one-interview rule, calibrated,
    "Changes before the tag") concerned a rule that is now replaced; every rule and setting is
    within 0.004. The decision (10 slots) stands.

## Changes before the tag

These were made while this file was still a draft, so they are not deviations; they are recorded
because each reverses something written here earlier.

- **Last-day rule applies to both estimates (Nov 14, evening).** The first decision of Nov 14
  forced the zero bar on the last day only for rules using the survival-aware estimate. That
  biased the comparison of the two estimates (research question 4): at h0 = 0 nobody is poached and
  the two estimates are equal, yet the tuned "survival-aware" one-interview rule scored 3.815
  against 3.706 for the naive one on 4,000 development episodes (`results/g2/g2_check.txt` at commit e233f7a). With equal estimates, the difference can only come from the last-day rule and from separate tuning; the
  retuned scores will show the split. Now the rule applies to both, the naive threshold rules were retuned at every
  setting, and a test requires identical per-episode payoffs from the two estimates at h0 = 0
  (`experiments/tests/test_tuning.py`). The price-directed rule is not affected: its tables handle
  the last day for both versions.
- **Calibrated base acceptance 0.85 to 0.80 (Nov 14).** At 0.85 the realised acceptance under the
  best tuned rule was 84.6% on the tuning episodes, outside the 76 to 84% benchmark. 0.80 is below
  the 0.85 to 0.90 range in our notes; it is chosen to put realised acceptance near the middle of
  the benchmark. All calibrated rules were retuned. The realised figure at 0.80 is in
  `results/g2/calibrated_check.txt`.

- **Slot view (Nov 15).** The stop rule "full pool against 10 slots differs by more than 0.02"
  fired once: the naive one-interview rule on the calibrated scenario scores 0.0201 lower with the
  full pool than with 10 slots (interval -0.030 to -0.010, 2,000 development episodes, after the
  retune under the new last-day rule). The 10-slot view costs that rule nothing; every other rule
  and setting is within 0.004. Decision: 10 slots stay.

## Deviations

- **Nov 21, 2026: final runs record different commits.** The training code gained the ablation
  options (reward shaping, the end-day variant, one-value overrides) at commit d2f45d6, after the
  tag (0f64099) and while the final runs were in progress. It is the only commit since the tag
  that touches the training code, the environment, the policies or the frozen configurations;
  the other commits add result files, scripts and documentation. Each run's `run.json` records
  the commit that was checked out when it started, so the runs carry several different commits
  (the first six carry 0f64099).
  The default path, the one every main run and the H4b arm uses, is unchanged. Evidence
  (`experiments/scripts/check_default_path.py`, output in `results/final/default_path_check.txt`):
  each actor's frozen configuration was trained for 20,480 steps at h0 = 0.05 with tuning seed
  101, once with the code of the tagged commit and once with the code after the change (commit
  3e73cbd). Every tensor of the saved policies is identical bit for bit, for all three actors,
  both for the final model and for the model saved at 80% of training. The check also confirms
  that the final model differs from the 80% model, so training did change the weights.
  From this note until the last final run has finished, no further change is made to the
  training code, the environment or the policies; if one becomes unavoidable, the owner is asked
  first.
- **Nov 21, 2026: the registered rule search on the small instance was run after the tag.**
  H1a compares the best tuned rule with the exact optimum of the small instance, but the rules had
  been tuned only at the six full-problem settings. By the owner's decision of Nov 21 the search
  was run after the tag with the registered budget: 40 configurations per rule family and
  estimate on the 4,000 tuning episodes, plus the best vector of each contained family
  (`experiments/scripts/tune_rules_small.py`, one process, results in `results/g3/rules_small/`
  and `results/g3/rules_small.txt`). It uses no final training seed and no evaluation episode,
  and no result of a final run was looked at to set it up. Two things differ from the full
  problem. The price-directed rule is built for Gaussian signals and does not exist on the small
  instance (binned signals), so four families are tuned. And the best rule of each family is
  scored exactly, by the solver's backward pass with the rule's action in place of the maximum
  (no sampling), which is the number H1a is judged on; the tuning-episode mean is shown beside it.
  *Result (Nov 21, `results/g3/rules_small.txt`).* Best rule on the tuning episodes: one
  interview with the survival-aware estimate, tuning mean 0.6269, exact value 0.61006, which is
  96.33% of the optimum 0.63333 (H1a asks for at least 95%, that is 0.60166): **H1a holds.** The
  two-interview rule with the naive estimate has the highest exact value, 0.61140 (96.54%). The
  exact scoring was checked against 40,000 development episodes for three rules; the differences
  are -0.21, +0.62 and +0.66 standard errors (`results/g3/rules_small_check.txt`). One caveat,
  which does not touch H1a: with binned signals the estimates take few values, and the naive
  static search stayed at its starting bar (exact value 0.312 against 0.552 for the
  survival-aware static rule), so the small-instance scores are not used to compare the two
  estimates.
- **Nov 25, 2026: wording of the decision rule fixed (18 points).** When the verdict script was
  written (Nov 21), 18 places were found where the registered wording allows more than one
  reading. The owner decided all of them on Nov 25, before any final run or rule was scored: the
  evaluation pool was still locked, no exact value of a final small-instance run had been
  computed, and the committed training curves of the final runs were not opened. Where the text
  was open, the reading the plan's prediction was built on was taken; where tuning-episode numbers
  already hinted at the outcome, the stricter reading. The values are in
  `experiments/configs/decision_rule.yaml`:
  1. The bootstrap redraws training seeds and episodes (not seeds only): on the tuning runs the
     episode noise of a paired difference is as large as the seed noise.
  2. The statistic over seeds is the interquartile mean, as the "Statistics" sentence says; the
     plain mean is reported beside it.
  3. Seeds of different actors or estimates are not paired; episodes are.
  4. "PPO" in H2a and H2b means each actor: one verdict per actor.
  5. The multiplicity correction covers the three actor-against-rule comparisons of H2b; H3 and
     H4b are uncorrected secondary results.
  6. The correction is Bonferroni on the intervals: the three H2b intervals are at the 98.33%
     level, and their p-values are Bonferroni-adjusted.
  7. H2a is judged by the decision rule on the 15 exact values (interval), not by the gate-check
     mark on the mean.
  8. H1b's range of 85 to 91% must hold at every full-problem setting, the no-pressure and the
     calibrated one included.
  9. H1b's shortfall is in percent of the bound.
  10. "Grows with h0" (H1b, H3) means every step up in h0 raises the estimate; the interval of
      last minus first is printed beside it.
  11. "h0 = 0" in H3 is the setting with acceptance decay and no poaching, not the no-pressure one.
  12. H4a swaps the estimate inside the survival-aware rule's own parameters; the separately
      tuned gap is reported beside it.
  13. H4a is judged on the best rule of each setting; other families are descriptive.
  14. "Raises payoff" in H4a needs the verdict "better" of the decision rule, so a gain inside
      the 2% margin does not count.
  15. A "measurable share" in H4a is one whose interval lies above zero; the share is reported.
  16. H4b's margin is 2% of the survival-aware agent's payoff.
  17. H4b's target payoff is 95% of the survival-aware agent's final payoff on the curve episodes.
  18. "Fewer steps" in H4b needs the interval of the difference in median steps above zero.

- **Nov 26, 2026: power outage during the final runs; six runs restarted from scratch.** The
  machine lost power at about 06:44 on Nov 26, during the h0 = 0.10 block. State found afterwards:
  300 of the 360 runs finished (all of the primary, H4b, small, no-pressure, h0 = 0 and h0 = 0.02
  blocks, and the index and unrestricted actors at h0 = 0.10, the last of them written at 02:07);
  6 runs in training (pooled actor, h0 = 0.10, seeds 1001 to 1006, all past 80% of training);
  54 not started (pooled, h0 = 0.10, seeds 1007 to 1015; the calibrated block). Every finished run
  was checked before anything was relaunched: all six files present and non-empty, both model
  files pass the zip CRC test, the 540 model files of the six committed blocks match
  `results/final/model_checksums.sha256`, the curve file loads with all 66 evaluations and its
  last mean equals the one in `run.json`, the log ends at the final step, and no committed file
  differs from git. No problem was found. The six interrupted runs were not resumed: the training
  code has no resume path, and the saved 80% model holds neither the environments' state nor the
  random-number state, so a resumed run could not be bit-identical to an uninterrupted one. Their
  partial folders were deleted and the runs are trained again from step 0 with the same seeds,
  configuration and code, by the same launch command. No seed is dropped or replaced, no result
  was looked at to decide this, and the evaluation pool stays locked. The block's `seeds.json`
  (15 seeds, written Nov 25) is unchanged, so the Dec 4 cutoff rule does not apply to it.

## Notes recorded after scoring (not deviations)

- **Dec 2, 2026: the plateau test of the final runs, its caveats, and an exploratory follow-up.**
  Written after the verdicts (`results/final/verdicts.txt`, Dec 1) and before any run of the
  follow-up below was started. Nothing here changes a verdict, a score or the decision rule.

  *What the registered test found.* The plateau test was applied as written (final model minus the
  model saved at 80% of training, 4,000 development episodes, interquartile mean over the 15
  seeds, flat only if the 95% interval lies inside +-1% of the final payoff). Its labels stand.
  The change is given in payoff and in percent of the final payoff.
  - Unrestricted actor: "changing" at all seven full-problem blocks. No pressure +0.048 (1.2%),
    h0 = 0 +0.073 (2.0%), h0 = 0.02 +0.041 (1.1%), h0 = 0.05 +0.036 (1.0%), h0 = 0.05 with the
    naive estimate +0.028 (0.8%), h0 = 0.10 +0.033 (1.0%), calibrated +0.065 (2.9%). All 15 seeds
    rise in every one of these blocks. Flat on the small instance (+0.002, 0.3%).
  - Index-structured actor: "changing" at no pressure +0.027 (0.7%), h0 = 0.02 +0.019 (0.5%),
    h0 = 0.05 +0.029 (0.8%) and h0 = 0.10 +0.017 (0.5%); "inconclusive" at h0 = 0 +0.016 (0.4%),
    calibrated +0.018 (0.8%) and the small instance +0.002 (0.2%); flat at h0 = 0.05 with the
    naive estimate +0.006 (0.2%).
  - Pooled actor: flat everywhere (-0.005 to +0.018, at most 0.5%) except calibrated, which is
    "inconclusive" (+0.015, 0.6%).

  *Caveats noticed after scoring.*
  1. The learning rate falls linearly to zero, so the last fifth of training carries about 4% of
     the summed step size (the last fifth of a triangle). A small late change is what this
     schedule produces whether or not a longer run would gain more; the test describes the end of
     this schedule and does not show what more steps would give.
  2. The labels are not ordered by the size of the change. The pooled actor at h0 = 0 is "flat"
     with +0.5%, the index-structured actor at h0 = 0.02 is "changing" with +0.5%, and the
     index-structured actor on the calibrated scenario is "inconclusive" with +0.8%. The label
     depends on the width of the interval as much as on the change.
  3. The index-structured label at h0 = 0.10 is borderline: the upper limit of the interval is
     0.0339 against a band of 0.0337. Two ten-thousandths lower and the label would be "flat".
  4. The doubling test that fixed the length of 10 million steps (`results/g2/doubling.txt`,
     Nov 16) used the starting hyperparameters (width 64, learning rate 3e-4, clip range 0.2,
     discount 0.999) at h0 = 0.05 only. The final runs use configuration 8 (width 256, learning
     rate 2.28e-4, clip range 0.1, discount 1.0). The evidence that 10 million steps suffice for
     configuration 8, and at settings other than h0 = 0.05, is therefore indirect.

  *Consequence.* Verdicts that involve the unrestricted actor hold at the registered training
  length: H3 most of all, and in H2b the size of its shortfall against the rule. They do not
  separate an effect of the architecture from an effect of training length.

  *Exploratory follow-up, recorded here before it runs.* The doubling test is repeated with the
  frozen configuration 8 for the unrestricted actor, with the pooled actor (same configuration)
  as control: 10 against 20 million steps, tuning seeds 101 to 103, at h0 = 0 (where the
  unrestricted shortfall and late gain are largest) and at h0 = 0.05 (the 10-million-step runs
  there are the tuning finalists, `results/g3/ppo_tuning/finals/<actor>/c08_s<seed>`). Scored
  greedy on the 4,000 development episodes, paired by seed and episode; reported are the gain
  from 10 to 20 million steps with its 95% interval, its label under the +-1% rule, and the
  unrestricted-minus-pooled gap at both lengths. Runs in `results/exploratory/doubling_c08/`,
  script `experiments/scripts/check_doubling_c08.py`. It uses no final training seed and no
  evaluation episode, is not a registered test, and cannot change any verdict; whatever it
  shows is reported, and labelled exploratory.

  *Result of the follow-up (added Dec 3, 2026, after the runs; exploratory).* All 18 runs finished
  (`results/exploratory/doubling_c08.txt`). From 10 to 20 million steps the unrestricted actor
  gains +0.041 at h0 = 0 (95% interval -0.018 to +0.114, 1.1% of the payoff, "inconclusive"; one
  seed of three, seed 102, carries the gain) and +0.000 at h0 = 0.05 (-0.018 to +0.019, "flat").
  The pooled actor gains +0.009 and +0.003 (both "flat"). Unrestricted minus pooled is -0.216 at
  10 million steps and -0.183 at 20 million at h0 = 0 (change +0.033, -0.031 to +0.104), and
  -0.061 and -0.064 at h0 = 0.05 (change -0.002, -0.034 to +0.029). The 80%-model test on the
  20-million-step runs still labels the unrestricted actor "changing" at h0 = 0.05 (+0.060 over
  the last fifth) although doubling gains nothing there, and its models at 16 million steps
  (3.44 to 3.48) score below the finished 10-million-step runs (3.52): the late rise mostly
  reflects the learning rate falling to zero, not learning that a longer run would continue.
  Reading: at h0 = 0.05 the unrestricted actor's payoff does not depend on doubling the budget;
  at h0 = 0 three seeds cannot rule out a modest gain, including one large enough to matter for
  H3 at that setting. No verdict changes. Correction made with this entry: the index-structured
  actor's change on the small instance is 0.2% of the payoff (0.25%), not 0.3% as first written
  above.
