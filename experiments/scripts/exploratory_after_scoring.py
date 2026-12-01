"""EXPLORATORY comparisons, written on Dec 1, 2026, AFTER the final scores and verdicts were seen.

  python experiments/scripts/exploratory_after_scoring.py     writes results/final/exploratory.txt

Nothing here is pre-registered and nothing here is a verdict on a hypothesis. The registered
verdicts are results/final/verdicts.txt (apply_decision_rule.py), which this script neither reads
nor changes. It reads only files written by score_final.py and plays no episode. It uses the
same comparison function and the same choices (interquartile mean, bootstrap over seeds and
episodes, seeds of two actors not paired) as the registered rule, so that the numbers can be set
beside the registered ones; every interval is at the 95% level with no multiplicity correction.

  A  every actor against the registered best rule at every full-problem setting (H2b is
     registered at the primary setting only)
  B  pooled minus index and unrestricted minus pooled at each poaching level (H3 is registered
     as unrestricted minus index)
  C  the price-directed rule with the survival-aware estimate against its naive version, with
     the estimate swapped (the registered H4a reading) and with each version tuned separately
  D  small instance, index actor: exact cost of each type of mistake, the three seeds below
     98% of the optimum against the other twelve
  E  per-seed payoff of every actor at every setting: plain mean, standard deviation, range,
     the seed with the lowest payoff, and the mean payoff with sampled instead of greedy actions
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apply_decision_rule import H0_LEVELS, Scores, episodes_as_units, fmt  # noqa: E402
from hiring.decision import compare  # noqa: E402
from score_final import FINAL, FULL_SETTINGS, best_rule  # noqa: E402

KW = dict(resample="seeds_and_episodes", pair_seeds=False, stat="iqm", level=0.95)


def main():
    S = Scores(FINAL)
    out = ["EXPLORATORY. Not pre-registered; written after the final scores and verdicts were seen (Dec 1, 2026).",
           "Not a verdict on any hypothesis. Same comparison function as the registered rule; 95% intervals, uncorrected.", ""]
    agents = {s: S.agents(f"{s}_survival", s) for s in FULL_SETTINGS}

    out.append("A. Actor minus the registered best rule (chosen on the tuning episodes), every full-problem setting")
    for s in FULL_SETTINGS:
        family, belief, _ = best_rule(s)
        rule = S.rule(s, f"{family}__{belief}")
        out.append(f"  {s}: {family} ({belief}) {rule.mean():.4f}")
        for actor in ("index", "pooled", "unrestricted"):
            out.append(f"    {actor:13s} {fmt(compare(agents[s][actor], rule[None, :], **KW))}")
    out.append("")

    out.append("B. Actor against actor at each poaching level")
    for s in H0_LEVELS:
        a = agents[s]
        out.append(f"  {s:8s} pooled minus index        {fmt(compare(a['pooled'], a['index'], **KW))}")
        out.append(f"  {s:8s} unrestricted minus pooled {fmt(compare(a['unrestricted'], a['pooled'], **KW))}")
    out.append("")

    out.append("C. Price-directed rule, survival-aware minus naive estimate (unit: the episode, paired)")
    for s in H0_LEVELS[1:] + ["calibrated"]:
        surv = episodes_as_units(S.rule(s, "price_directed__survival"))
        for label, other in (("estimate swapped ", "price_directed__naive_swapped"), ("tuned separately", "price_directed__naive")):
            out.append(f"  {s:10s} {label} {fmt(compare(surv, episodes_as_units(S.rule(s, other)), pair_seeds=True))}")
    out.append("")

    out.append("D. Small instance, index actor: exact cost of each type of mistake, percent of the optimum")
    rows = {}
    for meta in sorted((FINAL / "small_survival").glob("index_s*/exact.json")):
        e = json.loads(meta.read_text())
        m = json.loads((meta.parent / "mistakes.json").read_text())["loss_per_episode"]
        rows[int(meta.parent.name.rsplit("_s", 1)[1])] = (100 * e["exact_value"] / e["optimum"], {k: 100 * v / e["optimum"] for k, v in m.items()})
    weak = sorted(s for s, (share, _) in rows.items() if share < 98)
    for name, seeds in (("below 98%", weak), ("the others", sorted(set(rows) - set(weak)))):
        out.append(f"  {name} (seeds {', '.join(map(str, seeds))}; share of the optimum {np.mean([rows[s][0] for s in seeds]):.2f}%): "
                   + "; ".join(f"{k} {np.mean([rows[s][1][k] for s in seeds]):.2f}" for k in rows[seeds[0]][1]))
    out.append("")

    out.append("E. Per-seed payoff (each seed's mean over the evaluation episodes): mean, standard deviation, lowest, highest; sampled-action mean")
    for s in FULL_SETTINGS:
        for actor in ("index", "pooled", "unrestricted"):
            v = agents[s][actor].mean(axis=1)
            low = S.runs(f"{s}_survival")[actor][int(v.argmin())][0]
            out.append(f"  {s:11s} {actor:13s} {v.mean():.4f}  sd {v.std(ddof=1):.4f}  {v.min():.4f} (seed {low}) to {v.max():.4f}  "
                       f"sampled actions {np.mean([np.load(f / 'eval_sampled.npz')['ret'].mean() for _, f in S.runs(f'{s}_survival')[actor]]):.4f}")
    text = "\n".join(out)
    print(text)
    (FINAL / "exploratory.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
