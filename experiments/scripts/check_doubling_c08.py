"""EXPLORATORY doubling test of the frozen configuration 8: 10 against 20 million steps.

Not a pre-registered test (PREREGISTRATION.md, "Notes recorded after scoring", Dec 2): tuning seeds
101 to 103, development episodes, written after the verdicts. It cannot change any verdict.

The registered doubling test (check_doubling.py) used the starting hyperparameters at h0 = 0.05.
This one uses the configuration of the final runs, for the unrestricted actor and the pooled actor
(same configuration, the control), at h0 = 0 and h0 = 0.05. Separate runs, not continuations, so
each model is at the end of its own learning-rate schedule.

Reported per setting and actor: payoff at 10M and 20M per seed, the gain with its 95% interval, the
gain in percent of the 20M payoff and its label under the registered +-1% rule; and the
unrestricted-minus-pooled gap at 10M and at 20M and its change (does the gap close?).
Paired on 4,000 development episodes, greedy actions, masks on. Pairs not yet finished are skipped.
Writes results/exploratory/doubling_c08.{txt,json}.
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_plateau import BAND, BOOT, boot_interval, verdict  # noqa: E402
from hiring.config import episode_seeds, load_scenario  # noqa: E402
from hiring.evaluation import PPOPolicy, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "exploratory"
N = 4000
ACTORS = ("unrestricted", "pooled")
SEEDS = (101, 102, 103)
HEADER = "EXPLORATORY: not pre-registered as a test, tuning seeds, development episodes; cannot change any verdict."
# setting: (10M run folder, 20M run folder); the 10M runs at h0 = 0.05 are the tuning finalists
FOLDERS = {
    "h0_0": ("exploratory/doubling_c08/h0_0_10m/{actor}_s{seed}", "exploratory/doubling_c08/h0_0_20m/{actor}_s{seed}"),
    "h0_0.05": ("g3/ppo_tuning/finals/{actor}/c08_s{seed}", "exploratory/doubling_c08/h0_0.05_20m/{actor}_s{seed}"),
}


def meta(path):
    return json.loads((Path(path) / "run.json").read_text())


def job(path):
    import torch as th
    th.set_num_threads(1)
    cfg = meta(path)["config"]
    sc = load_scenario(cfg["scenario"], **(cfg.get("scenario_overrides") or {}))
    return path, evaluate(sc, PPOPolicy.load(Path(path) / "model.zip"), seeds=episode_seeds("dev", N))["ret"]


def gap_interval(u, p, rng):
    """95% interval of mean(u) - mean(p); u, p: runs x episodes. Runs of the two actors are redrawn
    separately (seeds of different actors are not paired), episodes together (they are)."""
    out = np.empty(BOOT)
    for b in range(BOOT):
        e = rng.integers(0, u.shape[1], u.shape[1])
        out[b] = (u[rng.integers(0, len(u), len(u))][:, e].mean() - p[rng.integers(0, len(p), len(p))][:, e].mean())
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def main():
    pairs = {(s, a, seed): tuple(str(ROOT / f.format(actor=a, seed=seed)) for f in FOLDERS[s])
             for s in FOLDERS for a in ACTORS for seed in SEEDS}
    pairs = {k: v for k, v in pairs.items() if all((Path(p) / "run.json").exists() for p in v)}
    for (s, a, seed), (short, long_) in pairs.items():      # same configuration, same setting, right lengths
        m10, m20 = meta(short), meta(long_)
        assert abs(m10["total_timesteps"] - 10e6) < 1e5 and abs(m20["total_timesteps"] - 20e6) < 1e5, (short, long_)
        for key in ("ppo", "hidden", "n_envs", "scenario", "scenario_overrides"):
            assert m10["config"][key] == m20["config"][key], (short, long_, key)
        assert m10["actor"] == m20["actor"] == a and m10["seed"] == m20["seed"] == seed and m10["h0"] == m20["h0"]
    paths = sorted({p for v in pairs.values() for p in v})
    with Pool(min(12, len(paths))) as pool:
        ret = dict(pool.map(job, paths))

    rng = np.random.default_rng(0)
    lines, rows, actors, gaps = [HEADER, ""], [], [], []
    for s in FOLDERS:
        at = {}                                             # actor -> (10M, 20M) arrays, runs x episodes
        lines += [f"Setting {s}", f"{'run':20s} {'10M':>8s} {'20M':>8s} {'gain':>8s} {'95% interval':>20s}"]
        for a in ACTORS:
            seeds = [seed for seed in SEEDS if (s, a, seed) in pairs]
            if not seeds:
                lines.append(f"{a}: no finished pair yet")
                continue
            x10 = np.stack([ret[pairs[(s, a, seed)][0]] for seed in seeds])
            x20 = np.stack([ret[pairs[(s, a, seed)][1]] for seed in seeds])
            at[a] = (x10, x20)
            d = x20 - x10
            for i, seed in enumerate(seeds):
                se = d[i].std(ddof=1) / np.sqrt(N)
                iv = [float(d[i].mean() - 1.96 * se), float(d[i].mean() + 1.96 * se)]
                rows.append(dict(setting=s, actor=a, seed=seed, at_10m=float(x10[i].mean()), at_20m=float(x20[i].mean()),
                                 gain=float(d[i].mean()), interval=iv))
                lines.append(f"{a + '_s' + str(seed):20s} {x10[i].mean():8.3f} {x20[i].mean():8.3f} {d[i].mean():+8.3f} "
                             f"{'[%+.3f, %+.3f]' % tuple(iv):>20s}")
            lo, hi = boot_interval(d, rng)
            final = float(x20.mean())
            v = verdict(lo, hi, final)
            actors.append(dict(setting=s, actor=a, runs=len(seeds), at_10m=float(x10.mean()), at_20m=final, gain=float(d.mean()),
                               interval=[float(lo), float(hi)], percent=100 * float(d.mean()) / final, band=BAND * final, label=v))
            lines.append(f"{a}: {len(seeds)} runs, 10M {x10.mean():.3f}, 20M {final:.3f}, gain {d.mean():+.3f} "
                         f"[{lo:+.3f}, {hi:+.3f}] = {100 * d.mean() / final:+.2f}% of the payoff, band +-{BAND * final:.3f}: {v}")
        if len(at) == 2:
            (u10, u20), (p10, p20) = at["unrestricted"], at["pooled"]
            g = dict(setting=s)
            for name, u, p in (("gap_10m", u10, p10), ("gap_20m", u20, p20), ("gap_change", u20 - u10, p20 - p10)):
                g[name] = float(u.mean() - p.mean())
                g[name + "_interval"] = gap_interval(u, p, rng)
            gaps.append(g)
            lines += [f"unrestricted minus pooled: at 10M {g['gap_10m']:+.3f} [{g['gap_10m_interval'][0]:+.3f}, {g['gap_10m_interval'][1]:+.3f}], "
                      f"at 20M {g['gap_20m']:+.3f} [{g['gap_20m_interval'][0]:+.3f}, {g['gap_20m_interval'][1]:+.3f}], "
                      f"change {g['gap_change']:+.3f} [{g['gap_change_interval'][0]:+.3f}, {g['gap_change_interval'][1]:+.3f}]"]
        lines.append("")
    lines += [f"Paired on {N:,} development episodes, greedy actions, masks on. Per-seed intervals: normal, over episodes.",
              f"Per-actor and gap intervals: bootstrap over runs and episodes, {BOOT:,} draws (plain mean over the three runs).",
              "Label: the registered +-1% rule applied to the gain from 10 to 20 million steps (flat, inconclusive, changing).",
              "Frozen configuration 8 for both actors. 10M runs at h0 = 0.05: the tuning finalists (results/g3/ppo_tuning/finals)."]
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "doubling_c08.txt").write_text(text + "\n")
    (OUT / "doubling_c08.json").write_text(json.dumps(dict(note=HEADER, episodes=N, runs=rows, actors=actors, gaps=gaps), indent=1))


if __name__ == "__main__":
    main()
