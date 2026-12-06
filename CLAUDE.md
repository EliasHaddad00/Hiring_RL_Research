# ELEN E6885 final project: hiring as a race against poaching

Reinforcement learning course project. Final report due **Dec 16, 2026**: at most 5 pages, double-column ICML format, code on GitHub, every result reproducible. Grading: Contribution 20%, Novelty 20%, Writing 20%, Completion 40%.

## Read these first

Everything about the what, why and how is in `context/`. Read the relevant file before making a design decision; do not re-derive or re-argue what they already settle.

| File | Use it for |
| --- | --- |
| `context/Research plan hiring as a race against poaching.md` | The working blueprint: components, acceptance tests, protocol, schedule, gates, decision rules. Start here. |
| `context/Hiring race RL research plan.md` | Full plan with sources, formulas, starting hyperparameters and derivations. Look things up here. |
| `context/Research_proposal_hiring_as_a_race_against_poaching.md` | The model, the research questions, related work and the novelty claim. |
| `context/Grading_criteria_clarification` | What a negative result must show to count. Plain text, no extension. |
| `context/Final Project - 2026.pdf` | The assignment and report structure. |

If the plan and the proposal disagree, the plan wins. If a file and the user disagree, the user wins; say so and offer to update the file.

## The project in brief

- **Problem.** Fill 3 roles in 60 days. Candidates arrive with hidden quality and a noisy resume. Interviews cost money and refine the estimate. Stronger candidates are poached faster, and offers are declined more often the longer a candidate has waited.
- **Our model.** A simulator we write ourselves (Gymnasium POMDP). Day order: arrivals, offers, interviews, poaching.
- **Our approach.** MaskablePPO (SB3-Contrib), one masked choice per step: pick a candidate and interview or offer, or end the day.
- **Our two ideas.** (1) Index-structured actor (one shared network scores each candidate) versus an unrestricted actor. (2) Survival-aware belief (corrects for strong candidates leaving first) versus the naive Gaussian estimate.
- **Yardsticks, built before the agents.** Tuned rules, an exact dynamic-programming optimum on a small instance, and a Lagrangian upper bound on the full problem.
- **Expected outcome.** PPO most likely ties the best rule on the full problem. That is a planned result, judged with a 2% equivalence margin fixed in advance.

Research questions: RQ1 how close simple rules get to the optimum; RQ2 whether PPO reaches the optimum on the small instance and beats the best rule on the full problem; RQ3 whether index structure survives departures; RQ4 whether the belief correction changes decisions.

## Folder layout

```
context/       the five reference files above; treat as read-only unless asked
experiments/   all code and configs
  hiring/      env.py, belief.py, rules.py, exact_dp.py, bounds.py, policies.py, seeding.py,
               config.py, pool.py, evaluation.py, training.py, tuning.py
  configs/     one file per experiment: hyperparameters, scenario, seed lists
  scripts/     tune_rules.py, tune_ppo.py, train.py, evaluate.py, final_runs.py (final runs and
               ablations), score_final.py, apply_decision_rule.py, diagnose_throughput.py, G1 checks, and reference/ (untouched-logic copy of the earlier simulator)
  analysis/    one script per figure or table, reading only saved results
  tests/       simulator statistics, determinism, belief, exact values, bound checks, policy tests
notes/         research papers and reading notes
paper/         ICML 2026 source and vector figures
results/       per-seed training logs, per-episode evaluation files, plots, summaries
```

Create subfolders as needed. Keep `PREREGISTRATION.md`, the lockfile and the `Makefile` at the project root.

## Stack

Python 3.11 or later. Gymnasium 1.4.0, Stable-Baselines3 2.9.2, SB3-Contrib 2.9.2, PyTorch, NumPy. Pin versions in a lockfile. CPU only.

Use the project environment: `.venv\Scripts\python.exe` (install with `pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu`).

Commands (fill in as they come to exist, and keep this list current):

- Fast tests (a few minutes: 3.5 on a fresh environment, Dec 6): `python -m pytest experiments/tests`
- Slow tests (v3 replay, 40,000-episode Monte Carlo; about 3 minutes): `python -m pytest experiments/tests -m slow`
- G1 checks, each writing to `results/g1/`: `python experiments/scripts/reproduce_rules.py`, `solve_small.py`, `measure_throughput.py`, `check_library.py`, `check_slot_view.py` (all five: `make g1`)
- Run one policy on a fixed episode pool: `python experiments/scripts/evaluate.py --help` (rules, `--policy ppo --model ...`, `--policy exact`, `--paired-with`)
- Train PPO, one run or several in parallel: `python experiments/scripts/train.py --config ppo_small --actor index unrestricted pooled --seed 101 102 103 --out results/g2/ppo_small`
- G2 checks, each writing to `results/g2/`: `compute_bounds.py` (upper bound, every setting), `check_price_rule.py`, `tune_rules.py` (40 configurations; `--robustness` for 360 at the primary setting), `check_small_ppo.py` (PPO against the exact policy), `check_g2.py` (bound above every rule and PPO run, slot view, interview cap, calibrated check)
- Train a frozen configuration at another setting or with the other estimate: `train.py --config ppo_final_index --setting small|none|h0_0|h0_0.02|h0_0.05|h0_0.10|calibrated --belief naive|survival` (`--skip-finished` skips runs that have `run.json`; `{actor}` in `--config` is filled in per run)
- Final runs: `python experiments/scripts/final_runs.py --list` (run table, count, hours) and `--launch --allow-final-seeds` (**only after the tag and the owner's word**); list in `configs/final_runs.yaml`, output in `results/final/<setting>_<estimate>/<actor>_s<seed>/`
- Ablations: `final_runs.py --launch-ablations --allow-final-seeds` (10 arms x seeds 1001 to 1003, list in `configs/final_runs.yaml`, output `results/final/ablations/<arm>/`); one arm by hand: `train.py --config ppo_final_index --setting h0_0.05 --override gamma=0.99` or `reward_shaping=true`, or `--actor index_end_pooled`. Code: `hiring/shaping.py`, `EndPooledExtractor` in `hiring/policies.py`; tests `test_ablations.py` must pass before any ablation run
- Models for the Release: `pack_models.py` (zips each finished setting into `results/final/release/`, writes `results/final/model_checksums.sha256`, which is committed; the owner uploads the zips to the Release `final-models`) and `fetch_models.py` (download, verify, unpack; `--verify-only`; `--tuning-search` also takes the optional zip of the 720 tuning-search models, uploaded Nov 21, which no result needs). Since Nov 21 the assistant uploads each zip itself with `gh` when a setting completes (Release `final-models`, a pre-release); an uploaded zip is never replaced. Part of the clean-clone reproduction of Dec 14
- G3 checks: `search_medians.py` (median search score by value, `results/g3/search_medians.txt`), `exact_values.py --runs <folder>` (exact value of every small-instance agent in a folder, pass rule on the mean per actor)
- Diagnostics: `check_plateau.py <runs folder>` (logged columns, plateau test on the curve), `check_plateau_checkpoints.py <runs folder>` (plateau test from `model_80.zip` and `model.zip` on 4,000 development episodes; the one that counts for runs made after Nov 15), `exact_values.py` (exact value of trained small-instance agents), `price_mistakes.py`, `copy_test.py`, `diagnose_throughput.py`
- Exploratory doubling test of configuration 8 (Dec 2 to 3; not a registered test, changes no verdict): `check_doubling_c08.py` pairs the 10M and 20M runs in `results/exploratory/doubling_c08/` (unrestricted and pooled, seeds 101 to 103, h0 = 0 and 0.05; the 10M runs at h0 = 0.05 are the tuning finalists) on 4,000 development episodes and writes `results/exploratory/doubling_c08.{txt,json}`. Result: unrestricted +0.041 (-0.018 to +0.114, inconclusive) at h0 = 0 and +0.000 (flat) at h0 = 0.05; the gap to the pooled actor stays (0.18 and 0.06). The 80%-model test still says "changing" on the 20M runs, so its label reflects the learning-rate decay more than unfinished learning. Plan and result are in `PREREGISTRATION.md`, "Notes recorded after scoring (not deviations)". Quote these numbers as exploratory only.
- Paper: `paper/main.tex`; style files are fetched locally (`paper/README.md`). MiKTeX is installed since Nov 21 (`%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64`); build with `latexmk -pdf main.tex` in `paper/` (needs MiKTeX's bin folder and Perl on PATH; MiKTeX stops with "cannot retrieve attributes" while PATH holds an entry that is a file, such as `...aude.exe`, so drop such entries from PATH for the build).
- Regenerate all figures and tables of the paper: `python experiments/analysis/make_figures.py` (`make figures` calls the same script; there is no `make` on this machine). One script each in `experiments/analysis/`, reading saved results only: `table_rules.py`, `table_belief.py`, `table_main.py`, `table_tuning.py`, `table_ablations.py`, `table_mistakes.py`, `fig_curves.py`; output in `paper/tables/` and `paper/figures/`. A cell shows `--` until its scores exist.
- Gate G4 pipeline (written Nov 21, tested on stand-in data only): `score_final.py --allow-evaluation-pool` (**only on the owner's word**; scores every final run and tuned rule on the evaluation episodes, per-episode payoffs into the run folders and `results/final/rules/`, resumes if interrupted, `--procs 1` by default), then `apply_decision_rule.py` (one verdict per hypothesis, `results/final/verdicts.txt`), then `make_figures.py`. The decision rule is `hiring/decision.py`. The 18 points where the pre-registered wording was open are in `configs/decision_rule.yaml`, all decided by the owner on Nov 25 before any scoring (recorded in `PREREGISTRATION.md`, Deviations); `apply_decision_rule.py` refuses to run on final results while any is undecided, and while any registered run is unscored. Never change a `decided` value without the owner.
- Pipeline test: the same three commands with `--stand-in` (tuning-seed models, development episodes, everything under `results/standin_not_results/`, git-ignored). Its numbers mean nothing and must never be quoted. Paper state and rules for placeholders are in the header of `paper/main.tex`

The environment runs Python 3.13.17 (since Nov 14; create it with `py -3.13 -m venv .venv`). Do not use Python 3.12.0: its `zipfile` breaks loading of saved SB3 models, and `test_setup.py` fails there.

## Rules for working in this project

### Evidence and honesty

- **Verify before you change.** Reviews, notes and earlier documents are claims, not facts. Check a claim against the paper or by running code before editing anything because of it, and say what you checked.
- **Label what is not ours.** Numbers marked "prototype" in the plan (exact optimum 0.6335, bound 4.31 / 4.17 / 4.00, price-directed rule 3.91 / 3.72 / 3.52) came from researchers' scripts, not this simulator. Treat them as targets to reproduce. Never present one as a result.
- **Report outcomes as they are.** If a test fails or a number does not reproduce, say so with the output. A mismatch is first investigated as a simulator-convention difference.
- **Cite only what has been opened.** Never cite a paper from memory or from a summary. Mark anything read only as an abstract.
- **Keep the novelty wording hedged.** "To our knowledge", with the search scope stated. Do not claim to be first to learn index policies, first to show index policies fail, or first to notice survivorship in beliefs.

### Experiments

- **Yardsticks before agents.** No full-problem PPO conclusions until the exact small instance, the bound and the tuned rules are in place and pass their checks.
- **Seed pools are separate and fixed in a config file:** tuning seeds, final training seeds, and episode seeds split into tuning and evaluation pools. Never tune on the final or evaluation pools. Never drop a seed.
- **Same tuning budget for rules and PPO.** PPO never gets less than the rules. PPO tuning (Nov 15): seeded random search, 40 configurations per actor, configuration 1 = starting values, seeds 101 to 103, 30% of the actor's final length, then the top 5 at full length; no Optuna. Tuned at h0 = 0.05 only (a recorded departure from the plan; the small-instance check is rerun on the winners), same 40 configurations for every actor, scored on the 4,000 tuning episodes: `tune_ppo.py --stage search|finals|report`, results in `results/g3/` (search models stay local, not in git).
- **Paired evaluation.** Every policy runs on the same evaluation episodes. Each episode seed fixes arrivals, qualities, interview noise and the departure and acceptance draws, indexed by candidate, not by call order.
- **Log every run:** return, policy loss, value loss, entropy, approximate KL, clip fraction. The grading clarification requires complete curves.
- **Always report unshaped return**, even when training uses reward shaping.
- **Pre-registration.** Once `PREREGISTRATION.md` is tagged, anything not in it is labelled exploratory. Do not change hypotheses, margins or seed lists after that; record deviations in the file.
- **Never skip, weaken or delete a test to make it pass.**

### Implementation pitfalls (each fails silently)

- The day-60 deadline returns `terminated=True`, not `truncated=True`.
- Scale observations by hand inside the environment, identically for every candidate slot. Do not use `VecNormalize` on observations; it breaks weight sharing.
- "End day" is always valid, and the environment asserts that the mask has at least one valid action.
- Always pass action masks at evaluation (maskable `evaluate_policy`, `MaskableEvalCallback`).
- The index-structured actor must replace SB3's final `action_net` with `nn.Identity()`; the default dense layer mixes candidates.
- Start with `gamma = 0.999`. At 0.99 over 200 steps only 13% of a terminal reward survives.
- Use `DummyVecEnv` and parallelise across runs, one process per core.
- Fix these three conventions once and keep the simulator, the exact solver and the bound consistent with them: at most one interview per candidate per day; offers resolved one at a time; a candidate interviewed today can be offered tomorrow at the earliest.

### Simulator conventions (decided Nov 12; the full text is the `env.py` docstring)

Change none of these without updating the environment, the exact solver, the bound and the tests together.

- **Day order.** Yesterday's interview results applied, arrivals, offers, interviews, poaching.
- **Strict phases.** After the first interview of a day, all offers are masked until the next day.
- **Interview results are visible next morning.** A result is held as pending and applied at the start of the next day, before offers; it is lost if the candidate is poached that night.
- **Interview limits.** One per candidate per day, 3 per day, 3 per candidate in total (2 on the small instance), none on the last day (masked). If more than 5% of hired candidates reach the per-candidate cap in any scenario, tell the user and rerun that scenario with a cap of 6 (seeding already draws 6 interview noises per candidate).
- **Slots.** 10 candidates shown, sorted by naive estimate (highest first, ties by arrival), for every policy and belief variant. Rules act through the same view as PPO.
- **Small-instance overflow.** Pool cap 2. On overflow the candidate with the lowest naive estimate is dropped automatically (newcomer included; ties: longest wait leaves). One function, `hiring/pool.py`, used by both `env.py` and `exact_dp.py`. PPO and rules are scored only against the automatic-drop optimum.
- **Last-day bar (Nov 14, revised the same evening).** Every threshold rule, with either estimate, offers to anyone with a positive estimate on the last day. The first version applied this to the survival-aware estimate only, which biased the naive versus survival-aware comparison (at h0 = 0 the estimates are equal, yet scores differed by 0.10), so it was reversed. `last_day_zero=False` replays the earlier rule form (G1 scripts).
- **Rule defaults.** A rule re-checks its offer bar after every offer and has no offer cap. The earlier simulator's start-of-day eligibility and 12-offers-per-day cap exist only as `v3_compat=True`, for reproduction.
- **Actions.** `Discrete(2N+1)`: 0..N-1 interview slot i, N..2N-1 offer slot i, 2N end day.

### Numbers reproduced in our simulator (Nov 12)

- **Belief.** A naive estimate of 1.0 (resume only) after 7 days is really 0.88, 0.72, 0.48 at h0 = 0.02, 0.05, 0.10 (quadrature 0.883, 0.721, 0.482). The 0.87 / 0.71 / 0.47 in `context/` came from a wide-band Monte Carlo and is superseded.
- **Exact small instance (T = 12).** Prototype convention ("choose" whom to drop): 0.63348, matching the prototype's 0.6335. Our convention (automatic drop): **0.63333**. Use 0.63333 as the optimum.
- **Earlier rule scores.** All reproduce within 0.05 from `notes/hiring_sim_v3.py`'s tuned parameters; see `results/g1/rule_reproduction.txt`.
- **Throughput.** MaskablePPO about 4,800 steps/s (unrestricted) and 3,700 (index actor) with 8 environments on one thread; `SubprocVecEnv` gives no gain.

### Decisions and numbers from week 2 (Nov 14; details in `PREREGISTRATION.md` and `results/g2/`)

- **Pool locks live in `hiring/config.py`.** `episode_seeds("evaluation")` and final training seeds raise unless explicitly unlocked. PPO curves use development episodes 1,090,000 onward.
- **PPO is scored greedy** (most probable valid action, masks on), in the evaluation callback and in final scoring. Sampled-action scores are reported beside it only.
- **One rule configuration** = one parameter vector scored on all 4,000 tuning episodes; 40 per family, estimate and setting; plus a 360-evaluation robustness search at the primary setting (if the best rule gains more than 2%, the stronger rule is the comparator). Since Nov 20 each threshold family is also scored at the best vector of every family it contains (up to 3 extra evaluations; `seed_contained` in `hiring/tuning.py`, run by `tune_rules.py`); the price-directed rule gets none.
- **Calibrated scenario (frozen Nov 15)**: resume noise 2.4, base acceptance 0.80, decay 0.003, h0 0.02, interview noise 2.2 (`configs/README.md`). Realised acceptance 79.3% under the best rule (benchmark 76 to 84%); interviews per hire 3.6 against a benchmark of about 20, a stated limitation.
- **Small-instance pass rule (Nov 15)**: exact value of the greedy policy at least 0.62067 (98% of 0.63333), from `exact_values.py`. The paired interval is a cross-check only.
- **Plateau rule (Nov 15)**: flat only if the 95% interval of the change over the last 20% of training lies inside +-1% of the final payoff; otherwise inconclusive or changing. Measured as the final model minus the model saved at 80% of training (`model_80.zip`, written by every run), both on 4,000 development episodes (`check_plateau_checkpoints.py`); the curve keeps 300 episodes per evaluation.
- **Training length (Nov 15)**: 3 million steps for the index actor, 10 million for the unrestricted and the pooled actor. Plateau evidence is the doubling test (gain from 10 to 20 million steps inside +-1% of the payoff; runs in `results/g2/ppo_stress_20m`, `check_doubling.py`): passed Nov 16, unrestricted +0.011 (-0.008 to +0.030), pooled +0.001 (-0.022 to +0.023); the 80% model test is descriptive only, because the learning rate falls to zero over the same stretch. Earlier wording: 3 million steps for the index actor, 10 million for the unrestricted actor (`train.py --steps 10000000`). At h0 = 0.05 the index actor gains +0.006 from 3 to 10 million steps and stays level with the tuned rule; the unrestricted actor gains +0.022 and stays 0.05 to 0.07 below it (`results/g2/stress_10m_scores.txt`; tuning seeds, no verdict).
- **Calibrated sources opened (Nov 20)**: every figure behind the calibrated scenario was read in its source (`configs/README.md`, "Sources opened"; entries in `paper/references.bib`). Calibrated gaps between the estimates after the Nov 20 rule-tuning fix: falling bar +0.097, one interview +0.192, two interviews +0.120 (the earlier +0.243 and +0.319 were overstated).
- **Chosen configurations (Nov 20, frozen)**: unrestricted 8, index 18, pooled 8, in `configs/ppo_final_<actor>.yaml` (do not edit; `CHOSEN` in `hiring/tuning_ppo.py`). Tuning ranges were not widened. Small-instance check on them passed Nov 21: 99.03% / 99.27% / 99.43% of the optimum (index / unrestricted / pooled, mean of seeds 101 to 103; `results/g3/small_check_exact_values.txt`).
- **`PREREGISTRATION.md` is tagged (Nov 21, tag `preregistration`)**: from now on any change to it goes under "Deviations". Final runs were launched Nov 21 (`results/final/launch_log.txt`); to continue a stopped launch run `final_runs.py --launch --allow-final-seeds` again. The evaluation pool stays locked until the owner says so.
- **Code freeze while the final runs train (owner, Nov 21; ended Nov 30 with the last ablation run)**: no change to `hiring/training.py`, `hiring/env.py`, `hiring/policies.py`, `hiring/shaping.py`, `scripts/train.py` or the frozen configs until the last final run has finished. If one seems unavoidable, stop and ask the owner first. `check_default_path.py` shows the default path gives bit-identical weights at the tagged commit and now (`results/final/default_path_check.txt`; recorded under Deviations).
- **Final runs (Nov 21)**: 360 runs = 3 actors x 7 settings x seeds 1001 to 1015 with the survival-aware estimate, plus the naive estimate at h0 = 0.05 (H4b). Order: primary, H4b arm, other settings, ablations. Cutoff rule: an other-settings block not started by the end of Dec 4 runs seeds 1001 to 1010 only (a deviation; the date decides, never a result). Ablations (30 runs, index actor, h0 = 0.05, seeds 1001 to 1003) and the definitions of reward shaping and the end-day variant are in `PREREGISTRATION.md`, "Final run list"; their code is written after the launch and no ablation run starts before its tests pass. 6 runs at a time (width 256; the machine ran out of memory at 12). Final-run models are not in git (`results/final/**/model*.zip` ignored; kept locally, later a GitHub Release); every other run file is committed.
- **Main final runs finished (Nov 28)**: all 360, 15 seeds in every block, so the Dec 4 cutoff never applied. A power outage on Nov 26 interrupted 6 runs (pooled, h0 = 0.10, seeds 1001 to 1006); they were deleted and trained again from step 0 with the same seeds, never resumed (training has no resume path; `PREREGISTRATION.md`, Deviations). After any interruption: check every finished run (all six files, zip CRC, checksums, curve and log complete) before relaunching, and delete folders without `run.json`. All 8 setting zips are on the Release. Ablations were launched Nov 29 on the owner's word and all 30 runs finished Nov 30 (`models_ablations.zip` on the Release), so all training is done and the code freeze has ended. Once the pool is open, nothing is rerun, rescored or changed. In this session `gh release upload` and `git push` were sometimes blocked by the permission check: then prepare the commits and the zip and give the owner the two commands.
- **Scoring and verdicts done (Dec 1)**: the evaluation pool was opened once on the owner's word (Nov 30); `score_final.py` scored 1,777 items in one pass (19 hours against the 6.5 hour estimate; single process) and `apply_decision_rule.py` and `make_figures.py` ran as registered, no file changed. Verdicts (`results/final/verdicts.txt`, quote from there only): H1a holds; H1b does not; H2a holds for pooled and unrestricted, not index (three seeds at 95 to 96% of the optimum); H2b holds for all three actors (equivalent to the best rule; the unrestricted actor is 0.044 below it, inside the margin); H3 does not hold (the unrestricted actor is 0.107 below the index actor at h0 = 0 and the gap closes as h0 rises); H4a holds; H4b does not (payoffs equivalent, no gain in speed). The plateau test says "changing" for the unrestricted actor at every full-problem setting, so its shortfall is not separated from training length. Never rescore or rerun the verdicts. Next step: the paper results; `paper/main.tex` only on the owner's word.
- **Slot view stays at 10** (Nov 15): the 0.02 stop rule fired once, in the harmless direction; recorded in `PREREGISTRATION.md`.
- **Upper bound (ours).** 4.341 / 4.290 / 4.158 / 3.985 / 3.768 at no pressure / h0 = 0 / 0.02 / 0.05 / 0.10. One grid refinement lowers each of these five by under 0.004 and the calibrated bound (2.651) by 0.005; a second refinement by at most 0.001 more (`results/g2/bounds.txt`). The prototype's 4.172 at h0 = 0.02 is reproduced exactly with its grid and arrival integration; the 4.31 / 4.17 / 4.00 targets are superseded by our numbers. Small instance: 0.862 against the exact 0.63348.
- **Price-directed rule (ours, 4,000 development episodes).** Untuned 3.872 / 3.722 / 3.544 at h0 = 0 / 0.02 / 0.05 (prototype targets 3.91 / 3.72 / 3.52). Tuned (40 configurations) it is the best rule at every setting: 4.016 / 3.892 / 3.743 / 3.560 / 3.396 at no pressure / h0 = 0 / 0.02 / 0.05 / 0.10 and 2.411 calibrated, 89 to 93% of the bound. It is the rule PPO must match. The earlier best rule at h0 = 0.05 scored 3.42.
- **Interview cap.** 10 to 18% of the tuned price-directed rule hires reach the cap of 3 at no pressure, h0 = 0 and calibrated (under 5% elsewhere; under 2.5% for the trained PPO agents at h0 = 0.05). With a cap of 6 on the same episodes the payoff changes by at most 0.008 and the bound by at most 0.001. The user kept the cap at 3 (Nov 14); recorded in `PREREGISTRATION.md`.
- **PPO on the small instance, starting hyperparameters, seeds 101 to 103, 3 million steps.** Exact values (`exact_values.py`, no sampling): index actor 99.2 to 99.3% of the optimum, unrestricted actor 97.7 to 98.1% (just outside 2%). Supervised copies of the exact policy reach 99.6% (index) and 99.99% (pooled, unrestricted), so the unrestricted shortfall is a training matter, not an architecture limit. A gate check, not a result.
- **PPO on the full problem, h0 = 0.05, same settings (first runs).** Greedy score on 4,000 development episodes: index actor 3.555 to 3.561, unrestricted 3.476 to 3.487; best tuned rule 3.560; bound 3.985. Plateau test under the +-1% rule: inconclusive on the 300-episode curves. Tuning seeds and development episodes: no verdict is drawn from these.
- **Curve evaluations: order fixed Nov 15.** Runs whose `run.json` has `eval_episode_order: fixed` play the curve episodes in the same order at every evaluation. Earlier runs start each evaluation one episode later; rotate evaluation k back by k before pairing by episode (`check_plateau.py` does this for those runs only).
- **Throughput in real training** (`diagnose_throughput.py`, small instance): 5,080 steps/s for one run alone without evaluation, 3,110 with six runs in parallel and evaluation on. Full-problem runs are slower (about 860 steps/s with nine jobs on the machine; 3 million steps took 58 minutes). Other jobs on the machine slow training a lot.
- **Several multi-threaded NumPy workers at once are very slow.** Scripts that use a process pool set `OMP_NUM_THREADS=1` before importing NumPy.

### Scope

Out of scope unless the user says otherwise: adapted bandit baselines, DQN, attention policies, and the fairness, salary and multi-stage interview extensions. If time runs short, follow the cut list in the plan. Never cut the exact small instance, the upper bound, complete learning curves, the tuning table or the failure-mode analysis.

## Schedule and gates

| Gate | Date | Pass when |
| --- | --- | --- |
| G1 | Nov 18 | Environment tests pass; earlier rule scores reproduce within 0.05; exact instance reproduces; throughput measured |
| G2 | Nov 25 | Bound is above every rule at every setting; price-directed rule evaluated; at least one PPO agent within 2% of the exact optimum |
| G3 | Dec 2 | Configurations frozen; pre-registration tagged; final seeds launched |
| G4 | Dec 9 | Every run evaluated; every decision rule applied; figures regenerate with one command |
| Submit | Dec 16 | Draft Dec 12, clean-clone reproduction Dec 14 (including `fetch_models.py`: every model downloaded from the Release and its checksum verified), PDF frozen Dec 15 |

Clean-clone reproduction passed Dec 6 (ahead of Dec 14; independent agent as the grader, Windows 11, Python 3.13.17): every step passed and all compared values were identical. The grader's procedure is `README.md`, "Reproduce the results"; `paper/main.pdf` is committed since Dec 6 and is the submitted report.

When asked what to do next, check which gate is current and what its pass test still needs. The current state, paused jobs and open decisions are in `README.md`, section "Where the project stands"; keep that section current.

## How to write for the user

- Lead with the answer or the result. Keep explanations short; use a simple table when comparing things.
- Plain words over jargon. Define a term the first time it appears.
- State what was verified and what was not.
- In the paper, keep tested mechanisms separate from conjecture.

## Keeping this file current

Update this file when a command, a convention or a decision changes. Keep it short: detail belongs in `context/`.
