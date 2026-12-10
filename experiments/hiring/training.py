"""One MaskablePPO training run on the hiring simulator.

Fixed for every run (implementation pitfalls of this project):
  - DummyVecEnv and one torch thread; runs are parallelised across processes, one per core.
  - Observations are scaled inside the environment. VecNormalize is never used.
  - The evaluation callback is maskable, plays fixed development episodes and takes the most
    probable valid action, the same setting as final scoring (PREREGISTRATION.md).
  - The reward is unshaped, so the logged return is the payoff. Only the shaping ablation
    (reward_shaping: true in the config) trains on a shaped reward; its logged return and its
    evaluations are still the unshaped payoff (hiring/shaping.py).
  - progress.csv holds: rollout/ep_rew_mean and eval/mean_reward (return), train/policy_gradient_loss,
    train/value_loss, train/entropy_loss, train/approx_kl, train/clip_fraction, and
    train/normalized_entropy (entropy divided by the log of the number of valid actions).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from .config import CONFIG_DIR, SETTINGS, check_training_seed, episode_seeds, load_scenario
from .env import HiringEnv

REQUIRED_COLUMNS = ("rollout/ep_rew_mean", "train/policy_gradient_loss", "train/value_loss",
                    "train/entropy_loss", "train/approx_kl", "train/clip_fraction")
ACTORS = ("unrestricted", "index", "pooled")
ABLATION_ACTORS = ("index_end_pooled",)   # index actor, pool summary in the "end day" logit only
EVAL_POOL_OFFSET = 90_000       # curve episodes: dev seeds 1,090,000 onward, apart from scoring episodes
CHECKPOINT_SHARE = 0.8          # model_80.zip: the model at 80% of training, for the plateau test
ROOT = Path(__file__).resolve().parents[2]


class LinearSchedule:
    """Learning rate falling linearly to zero. A named class, not a lambda: SB3 stores the schedule
    inside model.zip, and a lambda is stored with the full local path of this file."""

    def __init__(self, start: float):
        self.start = float(start)

    def __call__(self, progress_remaining: float) -> float:
        return self.start * progress_remaining


def load_run_config(name_or_path: str) -> dict:
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    return yaml.safe_load(path.read_text())


def run_config(name_or_path: str, setting: str | None = None, belief: str | None = None) -> dict:
    """A run config moved to another setting (config.SETTINGS) and, for the belief arm, to the other
    estimate in the observation. Hyperparameters are untouched. On the small instance the curve
    uses the small-instance evaluation block (short episodes: more of them, more often)."""
    cfg = load_run_config(name_or_path)
    if setting is not None:
        scenario, overrides = SETTINGS[setting]
        cfg["scenario"], cfg["scenario_overrides"] = scenario, dict(overrides)
        if setting == "small":
            cfg["eval"] = load_run_config("ppo_small")["eval"]
    if belief is not None:
        assert belief in ("naive", "survival")
        cfg["scenario_overrides"] = dict(cfg.get("scenario_overrides") or {}, obs_belief=belief)
    return cfg


def override(cfg: dict, key: str, value) -> dict:
    """One value changed in a run config (ablations): a PPO hyperparameter, or reward_shaping."""
    assert key in cfg["ppo"] or key == "reward_shaping", f"unknown override {key}"
    if key in cfg["ppo"]:
        cfg["ppo"] = dict(cfg["ppo"], **{key: value})
    else:
        cfg[key] = value
    return cfg


def make_training_env(cfg: dict, sc, n_envs: int, seed: int):
    """The vectorised training environment. With reward_shaping the shaping wrapper sits outside
    Monitor, so PPO sees the shaped reward and the log keeps the unshaped return."""
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv
    if not cfg.get("reward_shaping"):
        return make_vec_env(lambda: HiringEnv(sc), n_envs=n_envs, seed=int(seed), vec_env_cls=DummyVecEnv)
    from .shaping import ShapedReward
    return make_vec_env(lambda: HiringEnv(sc), n_envs=n_envs, seed=int(seed), vec_env_cls=DummyVecEnv,
                        wrapper_class=ShapedReward, wrapper_kwargs=dict(gamma=cfg["ppo"]["gamma"]))


def commit_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return "unknown"


def _normalized_entropy_callback():
    import torch as th
    from stable_baselines3.common.callbacks import BaseCallback

    class NormalizedEntropy(BaseCallback):
        """Entropy / log(valid actions), averaged over the rollout's states with a real choice."""

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            buf = self.model.rollout_buffer
            obs = buf.observations.reshape(-1, buf.observations.shape[-1])
            masks = buf.action_masks.reshape(obs.shape[0], -1).astype(bool)
            n_valid = masks.sum(1)
            keep = n_valid >= 2
            if not keep.any():
                return
            with th.no_grad():
                dist = self.model.policy.get_distribution(th.as_tensor(obs[keep]), action_masks=masks[keep])
                ent = dist.entropy().numpy()
            self.logger.record("train/normalized_entropy", float(np.mean(ent / np.log(n_valid[keep]))))
            self.logger.record("rollout/valid_actions_mean", float(n_valid.mean()))

    return NormalizedEntropy()


def _timed_eval_class():
    from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

    class TimedEval(MaskableEvalCallback):
        """MaskableEvalCallback that plays the fixed episodes in the same order at every evaluation
        and records how long the evaluations take.

        Without the rewind each evaluation would start one episode later: the vectorised environment
        resets once more after the last episode of an evaluation, which uses up one seed of the list.
        """
        seconds = 0.0

        def _on_step(self) -> bool:
            due = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
            if due:
                for e in self.eval_env.envs:
                    e.unwrapped._seed_cursor = 0
            t0 = time.perf_counter()
            out = super()._on_step()
            if due:
                self.seconds += time.perf_counter() - t0
            return out

    return TimedEval


def _checkpoint_callback(path: Path, at_step: int):
    from stable_baselines3.common.callbacks import BaseCallback

    class SaveOnce(BaseCallback):
        """Saves the model once, at the first step at or past `at_step` (the plateau test scores it)."""
        saved_at = None

        def _on_step(self) -> bool:
            if self.saved_at is None and self.num_timesteps >= at_step:
                self.model.save(path)
                self.saved_at = int(self.num_timesteps)
            return True

    return SaveOnce()


def train(cfg: dict, actor: str, seed: int, out_dir, total_timesteps: int | None = None,
          allow_final_seed: bool = False) -> dict:
    """Train one agent; write progress.csv, evaluations.npz, model.zip, model_80.zip (the model at
    80% of training) and run.json to out_dir."""
    import torch as th
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import CallbackList
    _TimedEval = _timed_eval_class()
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from .policies import IndexEndPooledPolicy, IndexPolicy, PooledIndexPolicy, index_policy_kwargs

    assert actor in ACTORS + ABLATION_ACTORS, f"actor must be one of {ACTORS + ABLATION_ACTORS}"
    check_training_seed(seed, allow_final=allow_final_seed)
    th.set_num_threads(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = load_scenario(cfg["scenario"], **(cfg.get("scenario_overrides") or {}))
    steps = int(total_timesteps if total_timesteps is not None else cfg["total_timesteps"])
    n_envs, p, ev = int(cfg["n_envs"]), dict(cfg["ppo"]), cfg["eval"]
    hidden = int(cfg.get("hidden", 64))

    venv = make_training_env(cfg, sc, n_envs, seed)
    lr0 = float(p.pop("learning_rate"))
    schedule = p.pop("lr_schedule", "linear")
    assert schedule in ("linear", "constant")
    lr = LinearSchedule(lr0) if schedule == "linear" else lr0
    if actor != "unrestricted":
        policy = dict(index=IndexPolicy, pooled=PooledIndexPolicy, index_end_pooled=IndexEndPooledPolicy)[actor]
        policy_kwargs = dict(index_policy_kwargs(HiringEnv(sc)), hidden=hidden)
    else:
        policy, policy_kwargs = "MlpPolicy", dict(net_arch=dict(pi=[hidden, hidden], vf=[hidden, hidden]))
    model = MaskablePPO(policy, venv, learning_rate=lr, policy_kwargs=policy_kwargs, seed=int(seed),
                        device="cpu", verbose=0, **p)
    model.set_logger(configure(str(out_dir), ["csv"]))

    # Fixed development episodes for the curve. One environment, so episodes are played in order;
    # the pool is cycled, so every evaluation uses the same set of episodes.
    # eval.episodes = 0 switches the curve off (throughput measurements only).
    callbacks, eval_seeds, eval_cb = [_normalized_entropy_callback()], [], None
    if int(ev["episodes"]) > 0:
        eval_seeds = list(episode_seeds("dev", int(ev["episodes"]), offset=EVAL_POOL_OFFSET))
        eval_env = DummyVecEnv([lambda: Monitor(HiringEnv(sc, episode_seeds=eval_seeds))])
        eval_cb = _TimedEval(eval_env, n_eval_episodes=len(eval_seeds),
                             eval_freq=max(1, int(ev["freq_steps"]) // n_envs),
                             deterministic=True, log_path=str(out_dir), best_model_save_path=None,
                             verbose=0, warn=False)
        callbacks.append(eval_cb)
    ckpt_cb = _checkpoint_callback(out_dir / "model_80", int(np.ceil(CHECKPOINT_SHARE * steps)))
    callbacks.append(ckpt_cb)
    t0 = time.perf_counter()
    model.learn(total_timesteps=steps, callback=CallbackList(callbacks))
    wall = time.perf_counter() - t0
    model.logger.close()
    model.save(out_dir / "model")
    venv.close()
    if eval_cb is not None:
        eval_env.close()
    meta = dict(actor=actor, seed=int(seed), scenario=sc.name, h0=sc.h0, accept_decay=sc.accept_decay,
                obs_belief=sc.obs_belief, total_timesteps=int(model.num_timesteps), wall_seconds=wall,
                steps_per_second=model.num_timesteps / wall, config=cfg, commit=commit_hash(),
                eval_episode_seeds=[eval_seeds[0], eval_seeds[-1]] if eval_seeds else None,
                eval_deterministic=True, eval_episode_order="fixed", checkpoint_80_step=ckpt_cb.saved_at,
                torch_threads=th.get_num_threads(),
                eval_seconds=float(eval_cb.seconds) if eval_cb is not None else 0.0,
                last_eval_mean=float(eval_cb.last_mean_reward) if eval_cb is not None else None)
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1))
    return meta
