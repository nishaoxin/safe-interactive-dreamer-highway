"""Atomic single-run worker invoked by scheduler_v2.py for any v2 experiment job."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
torch.set_num_threads(1)

from src.env.interactive_highway import make_env
from src.env.rule_agents import IDMMOBILSameObsAgent
from src.baselines.lagrangian_sb3 import train_sb3_v2
from src.world_model.safe_dreamer import DreamerConfig
from src.world_model.trainer import train_dreamer_v2, train_bc_baseline


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-json", type=str, required=True)
    args = parser.parse_args()

    with open(args.job_json, "r", encoding="utf-8") as f:
        job = json.load(f)

    run_dir = job["run_dir"]
    final_eval_path = os.path.join(run_dir, "final_eval.json")
    if os.path.exists(final_eval_path):
        print(f"[SKIP] Already completed: {final_eval_path}", flush=True)
        return

    os.makedirs(run_dir, exist_ok=True)
    job["git_commit"] = _git_hash()
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)

    algo = job["algo"]
    seed = int(job["seed"])
    steps = int(job["steps"])
    obs_mode = job.get("obs_mode", "persistent")
    cost_limit = float(job.get("cost_limit", 0.04))
    hp = dict(job.get("hparams", {}))
    eval_freq = int(job.get("eval_freq", 10_000))
    eval_seeds = job.get("eval_seeds", list(range(900_000, 900_030)))
    final_eval_seeds = job.get("final_eval_seeds", list(range(1_000_000, 1_000_100)))
    env_kwargs = dict(job.get("env_kwargs", {}))
    env_kwargs["obs_mode"] = obs_mode

    train_env_fn = lambda: make_env(**env_kwargs)
    eval_env_fn = lambda: make_env(**env_kwargs)

    if algo == "bc_5k":
        train_bc_baseline(
            train_env_fn=train_env_fn,
            eval_env_fn=eval_env_fn,
            expert_agent=IDMMOBILSameObsAgent(),
            demo_steps=int(job.get("demo_steps", 5000)),
            seed=seed,
            run_dir=run_dir,
            final_eval_seeds=final_eval_seeds,
            device="cpu",
        )
    elif algo in ("ppo", "ppo_lag", "recurrent_ppo", "recurrent_ppo_lag", "dqn"):
        train_sb3_v2(
            algo=algo,
            train_env_fn=train_env_fn,
            eval_env_fn=eval_env_fn,
            total_timesteps=steps,
            seed=seed,
            run_dir=run_dir,
            hparams=hp,
            cost_limit=cost_limit,
            eval_freq=eval_freq,
            eval_seeds=eval_seeds,
            final_eval_seeds=final_eval_seeds,
            resume_from=job.get("resume_from"),
            device="cpu",
        )
    elif algo.startswith("dreamer") or algo.startswith("safe_dreamer"):
        feat_dim = 13 if obs_mode == "oracle" else 10
        cfg = DreamerConfig(
            num_entities=9,
            entity_feat_dim=feat_dim,
            encoder_type=str(hp.get("encoder_type", "attention")),
            wm_lr=float(hp.get("wm_lr", 3e-4)),
            actor_lr=float(hp.get("actor_lr", 1e-4)),
            critic_lr=float(hp.get("critic_lr", 2e-4)),
            entropy_coef=float(hp.get("entropy_coef", 8e-3)),
            imag_horizon=int(hp.get("imag_horizon", 15)),
            use_safety=bool(hp.get("use_safety", True)),
            use_cost_weighting=bool(hp.get("use_cost_weighting", True)),
            cost_loss_weight=float(hp.get("cost_loss_weight", 3.0)),
            risk_sample_ratio=float(hp.get("risk_sample_ratio", 0.35)),
            cost_limit=cost_limit,
            pid_kp=float(hp.get("pid_kp", 0.25)),
            pid_ki=float(hp.get("pid_ki", 0.005)),
            pid_kd=float(hp.get("pid_kd", 0.05)),
            lagrange_init=float(hp.get("lagrange_init", 0.15)),
            lagrange_max=float(hp.get("lagrange_max", 3.0)),
            fixed_lagrange=hp.get("fixed_lagrange", None),
            batch_size=int(hp.get("batch_size", 32)),
            seq_len=int(hp.get("seq_len", 24)),
            train_every=int(hp.get("train_every", 4)),
            grad_steps=int(hp.get("grad_steps", 1)),
        )
        ws_steps = int(job.get("warmstart_steps", 0))
        ws_agent = IDMMOBILSameObsAgent() if ws_steps > 0 else None
        train_dreamer_v2(
            algo_name=job.get("name", algo),
            cfg=cfg,
            train_env_fn=train_env_fn,
            eval_env_fn=eval_env_fn,
            total_timesteps=steps,
            seed=seed,
            run_dir=run_dir,
            prefill_steps=0 if ws_steps > 0 else 1000,
            eval_freq=eval_freq,
            eval_seeds=eval_seeds,
            final_eval_seeds=final_eval_seeds,
            warmstart_agent=ws_agent,
            warmstart_steps=ws_steps,
            warmstart_updates=int(job.get("warmstart_updates", 400)),
            device="cuda" if torch.cuda.is_available() else "cpu",
            verbose=True,
        )
    else:
        raise ValueError(f"Unknown algo: {algo}")


if __name__ == "__main__":
    main()
