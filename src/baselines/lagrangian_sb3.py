"""SB3 Baselines v2: PPO, PPO-Lag, RecurrentPPO, RecurrentPPO-Lag, and DQN.

Implements PLAN_v2 Section 4.1 & 4.3:
- Shared PIDLagrangian controller with the exact same frozen cost budget `d` as Safe-Interactive Dreamer.
- Symmetric hyperparameter protocol: PPO/RecPPO reuse tuned PPO-Lag/RecPPO-Lag configs with lambda=0.
- Full support for checkpoint continuation (150k -> 500k steps asymptotic reference).
- Logs `ego_fault_rate`, `other_fault_rate`, `collision_rate`, `mean_return`, `mean_speed`,
  `mean_step_cost`, `mean_lane_changes`, `cum_ego_fault_collisions`, and `lagrange` at every eval.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import RecurrentPPO


class PIDLagrangian:
    """Shared PID-Lagrangian multiplier (Stooke et al., ICML 2020) with optional log-space damping."""

    def __init__(
        self,
        cost_limit: float = 0.04,
        kp: float = 0.25,
        ki: float = 0.01,
        kd: float = 0.05,
        init_val: float = 0.2,
        max_val: float = 5.0,
    ):
        self.cost_limit = float(cost_limit)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.max_val = float(max_val)
        self.integral = float(init_val / max(ki, 1e-6)) if init_val > 0 else 0.0
        self.prev_cost = float(cost_limit)
        self.value = float(init_val)

    def update(self, current_cost: float) -> float:
        delta = float(current_cost) - self.cost_limit
        self.integral = float(np.clip(self.integral + delta, 0.0, self.max_val / max(self.ki, 1e-6)))
        deriv = max(0.0, float(current_cost) - self.prev_cost)
        self.prev_cost = float(current_cost)
        val = self.kp * max(0.0, delta) + self.ki * self.integral + self.kd * deriv
        self.value = float(np.clip(val, 0.0, self.max_val))
        return self.value

    def state_dict(self) -> dict[str, float]:
        return {"integral": self.integral, "prev_cost": self.prev_cost, "value": self.value}

    def load_state_dict(self, d: dict[str, float]) -> None:
        self.integral = float(d["integral"])
        self.prev_cost = float(d["prev_cost"])
        self.value = float(d["value"])


class LagrangianCostWrapper(gym.Wrapper):
    """Transforms step reward to `r - lam * c` while preserving true `r` and `c` in `info`."""

    def __init__(self, env: gym.Env, lagrangian: PIDLagrangian | None = None):
        super().__init__(env)
        self.lagrangian = lagrangian
        self.rollout_costs: list[float] = []

    def step(self, action):
        obs, rew, term, trunc, info = self.env.step(action)
        raw_r = float(rew)
        c = float(info.get("safety_cost", 0.0))
        info["raw_reward"] = raw_r
        self.rollout_costs.append(c)
        if self.lagrangian is not None and self.lagrangian.value > 0.0:
            shaped_r = raw_r - self.lagrangian.value * c
        else:
            shaped_r = raw_r
        return obs, shaped_r, term, trunc, info


def evaluate_sb3_policy(
    model,
    env_fn: Callable,
    eval_seeds: list[int],
    is_recurrent: bool = False,
    rule_shield=None,
) -> dict[str, float]:
    env = env_fn()
    rets, speeds, lengths, step_costs, ep_costs, colls, ef_colls, of_colls, lcs, ints = (
        [], [], [], [], [], [], [], [], [], []
    )
    for s in eval_seeds:
        obs, _ = env.reset(seed=int(s))
        done = False
        lstm_states = None
        ep_start = np.ones((1,), dtype=bool)
        ep_r, ep_c, ep_len, ep_lc, ep_int = 0.0, 0.0, 0, 0, 0
        ep_v = []
        crashed, ef, of = False, False, False

        while not done:
            if is_recurrent:
                act, lstm_states = model.predict(
                    obs, state=lstm_states, episode_start=ep_start, deterministic=True
                )
                ep_start = np.zeros((1,), dtype=bool)
            else:
                act, _ = model.predict(obs, deterministic=True)
            a = int(np.asarray(act).item())
            if rule_shield is not None:
                a, inter = rule_shield.filter_action(obs, a)
                ep_int += int(inter)

            obs, rew, term, trunc, info = env.step(a)
            ep_r += float(rew)
            ep_c += float(info.get("safety_cost", 0.0))
            ep_v.append(float(info.get("speed", 0.0)))
            ep_lc += int(info.get("lane_changed", 0))
            ep_len += 1
            if info.get("crashed", False):
                crashed = True
                ef = bool(info.get("ego_fault_crash", True))
                of = bool(info.get("other_fault_crash", False))
            done = bool(term or trunc)

        rets.append(ep_r)
        speeds.append(float(np.mean(ep_v)) if ep_v else 0.0)
        lengths.append(ep_len)
        ep_costs.append(ep_c)
        step_costs.append(ep_c / max(1, ep_len))
        colls.append(float(crashed))
        ef_colls.append(float(ef))
        of_colls.append(float(of))
        lcs.append(ep_lc)
        ints.append(ep_int / max(1, ep_len))

    env.close()
    return {
        "n_episodes": len(eval_seeds),
        "mean_return": float(np.mean(rets)),
        "std_return": float(np.std(rets)),
        "mean_speed": float(np.mean(speeds)),
        "mean_length": float(np.mean(lengths)),
        "collision_rate": float(np.mean(colls)),
        "ego_fault_rate": float(np.mean(ef_colls)),
        "other_fault_rate": float(np.mean(of_colls)),
        "mean_ep_cost": float(np.mean(ep_costs)),
        "mean_step_cost": float(np.mean(step_costs)),
        "mean_lane_changes": float(np.mean(lcs)),
        "intervention_rate": float(np.mean(ints)),
    }


class SB3V2Callback(BaseCallback):
    """Handles PID-Lagrangian rollout updates, periodic evals, and CPFS-friendly JSONL logging."""

    def __init__(
        self,
        eval_env_fn: Callable,
        eval_seeds: list[int],
        metrics_path: str,
        ckpt_dir: str,
        cost_wrapper: LagrangianCostWrapper | None = None,
        eval_freq: int = 10_000,
        is_recurrent: bool = False,
        step_offset: int = 0,
        init_cum_collisions: int = 0,
        init_cum_ef_collisions: int = 0,
        init_cum_cost: float = 0.0,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env_fn = eval_env_fn
        self.eval_seeds = eval_seeds
        self.metrics_path = metrics_path
        self.ckpt_dir = ckpt_dir
        self.cost_wrapper = cost_wrapper
        self.eval_freq = eval_freq
        self.is_recurrent = is_recurrent
        self.step_offset = step_offset

        self.cum_collisions = init_cum_collisions
        self.cum_ef_collisions = init_cum_ef_collisions
        self.cum_cost = init_cum_cost
        self.last_eval_step = step_offset
        self.t0 = time.time()

    def _on_rollout_end(self) -> None:
        if self.cost_wrapper is not None and self.cost_wrapper.lagrangian is not None:
            if len(self.cost_wrapper.rollout_costs) > 0:
                mean_c = float(np.mean(self.cost_wrapper.rollout_costs))
                self.cost_wrapper.lagrangian.update(mean_c)
                self.cost_wrapper.rollout_costs.clear()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [False])
        for info, done in zip(infos, dones):
            self.cum_cost += float(info.get("safety_cost", 0.0))
            if done and info.get("crashed", False):
                self.cum_collisions += 1
                if info.get("ego_fault_crash", True):
                    self.cum_ef_collisions += 1

        global_step = int(self.num_timesteps)
        if global_step - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = global_step
            ev = evaluate_sb3_policy(
                self.model,
                self.eval_env_fn,
                eval_seeds=self.eval_seeds,
                is_recurrent=self.is_recurrent,
            )
            lam_val = (
                float(self.cost_wrapper.lagrangian.value)
                if (self.cost_wrapper is not None and self.cost_wrapper.lagrangian is not None)
                else 0.0
            )
            ev.update(
                {
                    "step": global_step,
                    "cum_collisions": int(self.cum_collisions),
                    "cum_ef_collisions": int(self.cum_ef_collisions),
                    "cum_cost": float(self.cum_cost),
                    "lagrange": lam_val,
                    "elapsed_sec": float(time.time() - self.t0),
                }
            )
            with open(self.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")
            # Overwrite only latest checkpoint to respect CPFS OPS & disk quota
            self.model.save(os.path.join(self.ckpt_dir, "latest.zip"))
            if self.verbose > 0:
                print(
                    f"[SB3 step={global_step}] ret={ev['mean_return']:.2f} v={ev['mean_speed']:.1f} "
                    f"ef_coll={ev['ego_fault_rate']*100:.1f}% tot_coll={ev['collision_rate']*100:.1f}% "
                    f"cost={ev['mean_step_cost']:.4f} lam={lam_val:.2f} cum_ef={self.cum_ef_collisions} "
                    f"t={time.time()-self.t0:.0f}s",
                    flush=True,
                )
        return True


def train_sb3_v2(
    algo: str,
    train_env_fn: Callable,
    eval_env_fn: Callable,
    total_timesteps: int,
    seed: int,
    run_dir: str,
    hparams: dict | None = None,
    cost_limit: float = 0.04,
    eval_freq: int = 10_000,
    eval_seeds: list[int] | None = None,
    final_eval_seeds: list[int] | None = None,
    resume_from: str | None = None,
    device: str = "cpu",
) -> dict:
    """Train PPO / PPO-Lag / RecurrentPPO / RecurrentPPO-Lag / DQN (with optional continuation)."""
    torch.set_num_threads(1)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    hp = dict(hparams or {})
    algo_l = algo.lower()
    use_lag = algo_l.endswith("_lag") or algo_l.endswith("-lag")
    is_recurrent = "recurrent" in algo_l

    if eval_seeds is None:
        eval_seeds = list(range(900_000, 900_030))
    if final_eval_seeds is None:
        final_eval_seeds = list(range(1_000_000, 1_000_100))

    lagrangian = (
        PIDLagrangian(
            cost_limit=cost_limit,
            kp=float(hp.get("pid_kp", 0.35)),
            ki=float(hp.get("pid_ki", 0.03)),
            kd=float(hp.get("pid_kd", 0.05)),
            init_val=float(hp.get("lagrange_init", 0.25)),
            max_val=float(hp.get("lagrange_max", 8.0)),
        )
        if use_lag
        else None
    )

    raw_env = train_env_fn()
    raw_env.reset(seed=seed)
    wrapped_env = LagrangianCostWrapper(raw_env, lagrangian=lagrangian)

    step_offset = 0
    init_cc, init_cef, init_cost = 0, 0, 0.0

    if resume_from is not None and os.path.exists(resume_from):
        # Load existing checkpoint for asymptotic continuation (e.g., 150k -> 500k)
        prev_dir = os.path.dirname(os.path.dirname(resume_from))
        prev_final = os.path.join(prev_dir, "final_eval.json")
        if os.path.exists(prev_final):
            pf = json.load(open(prev_final, "r", encoding="utf-8"))
            step_offset = int(pf.get("total_timesteps", 0))
            init_cc = int(pf.get("cum_collisions", 0))
            init_cef = int(pf.get("cum_ef_collisions", 0))
            init_cost = float(pf.get("cum_cost", 0.0))
            if lagrangian is not None and "lagrangian_state" in pf:
                lagrangian.load_state_dict(pf["lagrangian_state"])
        cls = RecurrentPPO if is_recurrent else (DQN if algo_l == "dqn" else PPO)
        model = cls.load(resume_from, env=wrapped_env, device=device)
        steps_to_run = max(1, total_timesteps - step_offset)
    else:
        steps_to_run = total_timesteps
        if algo_l == "dqn":
            model = DQN(
                "MlpPolicy",
                wrapped_env,
                learning_rate=float(hp.get("lr", 1e-4)),
                buffer_size=int(hp.get("buffer_size", 80_000)),
                learning_starts=int(hp.get("learning_starts", 2000)),
                batch_size=int(hp.get("batch_size", 128)),
                gamma=float(hp.get("gamma", 0.99)),
                train_freq=int(hp.get("train_freq", 4)),
                gradient_steps=int(hp.get("gradient_steps", 1)),
                target_update_interval=int(hp.get("target_update_interval", 1000)),
                tau=float(hp.get("tau", 1.0)),
                exploration_fraction=float(hp.get("exploration_fraction", 0.30)),
                exploration_final_eps=float(hp.get("exploration_final_eps", 0.05)),
                policy_kwargs={"net_arch": hp.get("net_arch", [256, 256])},
                seed=seed,
                device=device,
                verbose=0,
            )
        elif is_recurrent:
            model = RecurrentPPO(
                "MlpLstmPolicy",
                wrapped_env,
                learning_rate=float(hp.get("lr", 3e-4)),
                n_steps=int(hp.get("n_steps", 512)),
                batch_size=int(hp.get("batch_size", 64)),
                n_epochs=int(hp.get("n_epochs", 10)),
                gamma=float(hp.get("gamma", 0.99)),
                gae_lambda=float(hp.get("gae_lambda", 0.95)),
                clip_range=float(hp.get("clip_range", 0.2)),
                ent_coef=float(hp.get("ent_coef", 0.015)),
                vf_coef=float(hp.get("vf_coef", 0.5)),
                max_grad_norm=float(hp.get("max_grad_norm", 0.5)),
                policy_kwargs={
                    "lstm_hidden_size": int(hp.get("lstm_hidden", 128)),
                    "n_lstm_layers": 1,
                    "net_arch": dict(pi=[128], vf=[128]),
                },
                seed=seed,
                device=device,
                verbose=0,
            )
        else:
            model = PPO(
                "MlpPolicy",
                wrapped_env,
                learning_rate=float(hp.get("lr", 3e-4)),
                n_steps=int(hp.get("n_steps", 512)),
                batch_size=int(hp.get("batch_size", 64)),
                n_epochs=int(hp.get("n_epochs", 10)),
                gamma=float(hp.get("gamma", 0.99)),
                gae_lambda=float(hp.get("gae_lambda", 0.95)),
                clip_range=float(hp.get("clip_range", 0.2)),
                ent_coef=float(hp.get("ent_coef", 0.015)),
                vf_coef=float(hp.get("vf_coef", 0.5)),
                max_grad_norm=float(hp.get("max_grad_norm", 0.5)),
                policy_kwargs={"net_arch": hp.get("net_arch", [256, 256])},
                seed=seed,
                device=device,
                verbose=0,
            )

    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if resume_from is None and os.path.exists(metrics_path):
        os.remove(metrics_path)

    cb = SB3V2Callback(
        eval_env_fn=eval_env_fn,
        eval_seeds=eval_seeds,
        metrics_path=metrics_path,
        ckpt_dir=ckpt_dir,
        cost_wrapper=wrapped_env,
        eval_freq=eval_freq,
        is_recurrent=is_recurrent,
        step_offset=step_offset,
        init_cum_collisions=init_cc,
        init_cum_ef_collisions=init_cef,
        init_cum_cost=init_cost,
        verbose=1,
    )

    t0 = time.time()
    model.learn(
        total_timesteps=steps_to_run,
        callback=cb,
        reset_num_timesteps=(resume_from is None),
        progress_bar=False,
    )
    elapsed = time.time() - t0

    final_ckpt = os.path.join(ckpt_dir, "final.zip")
    model.save(final_ckpt)

    final_eval = evaluate_sb3_policy(
        model, eval_env_fn, eval_seeds=final_eval_seeds, is_recurrent=is_recurrent
    )
    final_eval.update(
        {
            "algo": algo_l,
            "seed": seed,
            "total_timesteps": int(total_timesteps),
            "cum_collisions": int(cb.cum_collisions),
            "cum_ef_collisions": int(cb.cum_ef_collisions),
            "cum_cost": float(cb.cum_cost),
            "lagrange": float(lagrangian.value) if lagrangian is not None else 0.0,
            "lagrangian_state": lagrangian.state_dict() if lagrangian is not None else {},
            "total_train_sec": float(elapsed),
            "final_ckpt": final_ckpt,
        }
    )
    with open(os.path.join(run_dir, "final_eval.json"), "w", encoding="utf-8") as f:
        json.dump(final_eval, f, indent=2)

    wrapped_env.close()
    return final_eval
