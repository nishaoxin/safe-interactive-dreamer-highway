"""Master Autonomous Server Pipeline (Phase 4 Fair Tuning -> Phase 5+6 Unified Pool -> Phase 6 Eval).

Designed to run unattended via `setsid nohup` on 4x H20-3e + 80 Xeon cores after Gates G1-G3 pass
and `docs/preregistration.md` is frozen. Fully resumable across restarts.

Architecture (PLAN_v2 Sections 4.3, 6, 8):
  Stage A (Phase 4): 4 representative methods (ppo_lag, recurrent_ppo_lag, safe_dreamer, dqn)
                     x 12 random-search configs x 2 tuning seeds {100, 101} x 60k steps = 96 runs.
                     Selects best config per method via pre-registered validation rule (strictly
                     disjoint from test seeds {0..4}) and propagates symmetric hparams to unconstrained
                     counterparts (ppo, recurrent_ppo, dreamer_wo_lag).
  Stage B (Phase 5+6 Training Pool): Single unified LPT queue (24 GPU slots + 48 CPU slots):
                     - E1 Main (8 methods x 5 seeds x 150k steps) + 10 asymptotic continuations (150k -> 500k)
                     - E3 Component Ablations (5 ablations x 5 seeds x 150k steps)
                     - E4 Imagination Horizon Scan (H in {3, 5, 10, 25} x 5 seeds x 150k; H=15 reused from E1)
                     - E7 Expert Warm-Start (5k expert counted inside 150k x 5 seeds) + Pure BC (5k x 5 seeds)
  Stage C (Phase 6 Evaluation): Runs `scripts/eval_suite_v2.py` (E2 linear probe + fingerprint,
                     E4 open-loop vs CV on 200 seqs, E5 continuous OOD curves, E6 safety-layer attribution).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from scripts.scheduler_v2 import run_job_pool

TUNING_SEEDS = [100, 101]
TEST_SEEDS = [0, 1, 2, 3, 4]
VAL_EVAL_SEEDS = list(range(850_000, 850_050))       # 50 validation episodes for Phase 4 tuning
ONLINE_EVAL_SEEDS = list(range(900_000, 900_030))    # 30 periodic online eval episodes
FINAL_TEST_SEEDS = list(range(1_000_000, 1_000_100)) # 100 paired final test episodes (PLAN_v2 §7)


def sample_tuning_configs(rng: np.random.Generator, n_configs: int = 12) -> dict[str, list[dict]]:
    """Generate 12 reproducible random-search configs per representative method (PLAN_v2 §4.3)."""
    configs: dict[str, list[dict]] = {"ppo_lag": [], "recurrent_ppo_lag": [], "safe_dreamer": [], "dqn": []}

    # Config 0 is always our sensible v2 anchor default; configs 1..11 are randomized around it
    configs["ppo_lag"].append(dict(lr=3e-4, n_steps=512, batch_size=64, ent_coef=0.015, clip_range=0.2, pid_kp=0.35, pid_ki=0.03, lagrange_max=8.0))
    for _ in range(n_configs - 1):
        configs["ppo_lag"].append(
            dict(
                lr=float(10 ** rng.uniform(-4.0, -3.0)),
                n_steps=int(rng.choice([256, 512, 1024])),
                batch_size=int(rng.choice([64, 128])),
                ent_coef=float(10 ** rng.uniform(-2.7, -1.3)),
                clip_range=float(rng.choice([0.15, 0.2, 0.25])),
                pid_kp=float(rng.choice([0.2, 0.35, 0.6])),
                pid_ki=float(rng.choice([0.01, 0.03, 0.06])),
                lagrange_max=float(rng.choice([5.0, 8.0, 12.0])),
            )
        )

    configs["recurrent_ppo_lag"].append(dict(lr=3e-4, n_steps=512, batch_size=64, ent_coef=0.015, clip_range=0.2, lstm_hidden=128, pid_kp=0.35, pid_ki=0.03, lagrange_max=8.0))
    for _ in range(n_configs - 1):
        configs["recurrent_ppo_lag"].append(
            dict(
                lr=float(10 ** rng.uniform(-4.0, -3.0)),
                n_steps=int(rng.choice([256, 512, 1024])),
                batch_size=int(rng.choice([64, 128])),
                ent_coef=float(10 ** rng.uniform(-2.7, -1.3)),
                clip_range=float(rng.choice([0.15, 0.2, 0.25])),
                lstm_hidden=int(rng.choice([64, 128, 256])),
                pid_kp=float(rng.choice([0.2, 0.35, 0.6])),
                pid_ki=float(rng.choice([0.01, 0.03, 0.06])),
                lagrange_max=float(rng.choice([5.0, 8.0, 12.0])),
            )
        )

    configs["safe_dreamer"].append(dict(wm_lr=3e-4, actor_lr=1e-4, critic_lr=2e-4, entropy_coef=8e-3, cost_loss_weight=3.0, pid_kp=0.25, pid_ki=0.005, lagrange_max=3.0, use_safety=True, encoder_type="attention", imag_horizon=15))
    for _ in range(n_configs - 1):
        configs["safe_dreamer"].append(
            dict(
                wm_lr=float(rng.choice([1.5e-4, 3e-4, 5e-4])),
                actor_lr=float(rng.choice([5e-5, 1e-4, 2e-4])),
                critic_lr=float(rng.choice([1e-4, 2e-4, 3e-4])),
                entropy_coef=float(10 ** rng.uniform(-2.7, -1.6)),
                cost_loss_weight=float(rng.choice([2.0, 3.0, 5.0])),
                pid_kp=float(rng.choice([0.15, 0.25, 0.45])),
                pid_ki=float(rng.choice([0.003, 0.006, 0.012])),
                lagrange_max=float(rng.choice([2.5, 4.0, 6.0])),
                use_safety=True,
                encoder_type="attention",
                imag_horizon=15,
            )
        )

    configs["dqn"].append(dict(lr=1e-4, buffer_size=80_000, batch_size=128, target_update_interval=1000, exploration_fraction=0.35, exploration_final_eps=0.05, train_freq=4))
    for _ in range(n_configs - 1):
        configs["dqn"].append(
            dict(
                lr=float(10 ** rng.uniform(-4.3, -3.2)),
                buffer_size=int(rng.choice([50_000, 100_000])),
                batch_size=int(rng.choice([64, 128, 256])),
                target_update_interval=int(rng.choice([500, 1000, 2000])),
                exploration_fraction=float(rng.choice([0.25, 0.35, 0.50])),
                exploration_final_eps=float(rng.choice([0.02, 0.05, 0.10])),
                train_freq=int(rng.choice([2, 4])),
            )
        )

    return configs


def select_best_tuning_configs(
    tuning_dir: str,
    configs: dict[str, list[dict]],
    ef_threshold: float,
) -> dict[str, dict]:
    """Select best config per method using pre-registered criterion (PLAN_v2 §4.3):
    Maximize mean validation return among configs with ego_fault_rate <= ef_threshold;
    if none meets threshold, pick config with lowest ego_fault_rate (ties broken by return).
    """
    selected = {}
    report = {}
    for method, cfg_list in configs.items():
        scored = []
        for idx, hp in enumerate(cfg_list):
            rets, efs, spds, costs = [], [], [], []
            for s in TUNING_SEEDS:
                fe_p = os.path.join(tuning_dir, method, f"cfg{idx:02d}", f"seed{s}", "final_eval.json")
                if os.path.exists(fe_p):
                    fe = json.load(open(fe_p, "r", encoding="utf-8"))
                    rets.append(fe["mean_return"])
                    efs.append(fe["ego_fault_rate"])
                    spds.append(fe["mean_speed"])
                    costs.append(fe["mean_step_cost"])
            if rets:
                scored.append(
                    {
                        "cfg_idx": idx,
                        "mean_return": float(np.mean(rets)),
                        "ego_fault_rate": float(np.mean(efs)),
                        "mean_speed": float(np.mean(spds)),
                        "mean_step_cost": float(np.mean(costs)),
                        "hparams": hp,
                    }
                )
        feasible = [x for x in scored if x["ego_fault_rate"] <= ef_threshold]
        if feasible:
            best = max(feasible, key=lambda x: x["mean_return"])
        else:
            best = min(scored, key=lambda x: (x["ego_fault_rate"], -x["mean_return"]))
        selected[method] = best["hparams"]
        report[method] = {"selected": best, "all_scored": scored, "ef_threshold": ef_threshold}
        print(
            f"[PHASE 4 SELECTED] {method:<18} -> cfg{best['cfg_idx']:02d} | "
            f"val_ret={best['mean_return']:.2f} val_ef={best['ego_fault_rate']*100:.1f}% "
            f"val_v={best['mean_speed']:.1f} (feasible={len(feasible)}/{len(scored)})",
            flush=True,
        )

    with open(os.path.join(tuning_dir, "selected_hparams.json"), "w", encoding="utf-8") as f:
        json.dump({"selected": selected, "report": report}, f, indent=2)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost-limit", type=float, required=True, help="Frozen shared cost budget d from Gate G1")
    parser.add_argument("--rule-ef", type=float, required=True, help="Rule same-obs ego_fault_rate from Gate G1")
    parser.add_argument("--main-steps", type=int, default=150_000)
    parser.add_argument("--tuning-steps", type=int, default=60_000)
    parser.add_argument("--asymp-steps", type=int, default=500_000)
    parser.add_argument("--slots-per-gpu", type=int, default=6)
    parser.add_argument("--cpu-slots", type=int, default=48)
    parser.add_argument("--skip-phase4", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    d = float(args.cost_limit)
    ef_thresh = float(args.rule_ef * 2.0)

    tuning_dir = os.path.join(ROOT, "results_v2", "tuning")
    os.makedirs(tuning_dir, exist_ok=True)
    rng = np.random.default_rng(20261202)
    tuning_cfgs = sample_tuning_configs(rng, n_configs=12)
    with open(os.path.join(tuning_dir, "search_space.json"), "w", encoding="utf-8") as f:
        json.dump(tuning_cfgs, f, indent=2)

    # ==================== STAGE A: PHASE 4 FAIR TUNING (96 RUNS x 60k) ====================
    sel_path = os.path.join(tuning_dir, "selected_hparams.json")
    if not args.skip_phase4:
        print(f"\n================ STAGE A: PHASE 4 FAIR TUNING (96 runs x {args.tuning_steps} steps, d={d:.4f}) ================", flush=True)
        p4_jobs = []
        for method, cfg_list in tuning_cfgs.items():
            res_type = "gpu" if method == "safe_dreamer" else "cpu"
            est = 4.0 if res_type == "gpu" else (2.0 if "recurrent" in method else 1.0)
            for idx, hp in enumerate(cfg_list):
                for s in TUNING_SEEDS:
                    p4_jobs.append(
                        {
                            "name": f"tune_{method}_cfg{idx:02d}_s{s}",
                            "exp_group": "tuning",
                            "algo": method,
                            "seed": s,
                            "steps": args.tuning_steps,
                            "obs_mode": "persistent",
                            "cost_limit": d,
                            "hparams": hp,
                            "eval_freq": 20_000,
                            "eval_seeds": VAL_EVAL_SEEDS[:20],
                            "final_eval_seeds": VAL_EVAL_SEEDS,
                            "run_dir": os.path.join(tuning_dir, method, f"cfg{idx:02d}", f"seed{s}"),
                            "resource": res_type,
                            "est_cost": est,
                        }
                    )
        run_job_pool(
            p4_jobs,
            num_gpus=4,
            slots_per_gpu=args.slots_per_gpu,
            cpu_slots=args.cpu_slots,
            job_spec_dir=os.path.join(ROOT, "jobs", "phase4_tuning"),
        )
        selected = select_best_tuning_configs(tuning_dir, tuning_cfgs, ef_threshold=ef_thresh)
    else:
        selected = json.load(open(sel_path, "r", encoding="utf-8"))["selected"]

    # ==================== STAGE B: PHASE 5+6 UNIFIED LPT TRAINING POOL ====================
    print(f"\n================ STAGE B: PHASE 5+6 UNIFIED TRAINING POOL (150k + 500k cont, d={d:.4f}) ================", flush=True)
    hp_ppo = dict(selected["ppo_lag"])
    hp_rppo = dict(selected["recurrent_ppo_lag"])
    hp_dqn = dict(selected["dqn"])
    hp_sd = dict(selected["safe_dreamer"])

    pool_jobs: list[dict] = []

    def _add_job(exp: str, mname: str, algo: str, seed: int, steps: int, hp: dict, obs_mode: str = "persistent", est: float = 10.0, **extra):
        res_type = "gpu" if algo.startswith(("dreamer", "safe_dreamer")) else "cpu"
        j = {
            "name": f"{exp}_{mname}_s{seed}",
            "exp_group": exp,
            "algo": algo,
            "seed": seed,
            "steps": steps,
            "obs_mode": obs_mode,
            "cost_limit": d,
            "hparams": hp,
            "eval_freq": 10_000,
            "eval_seeds": ONLINE_EVAL_SEEDS,
            "final_eval_seeds": FINAL_TEST_SEEDS,
            "run_dir": os.path.join(ROOT, "results_v2", exp, mname, f"seed{seed}"),
            "resource": res_type,
            "est_cost": est,
            **extra,
        }
        pool_jobs.append(j)

    # --- E1 Main 2x2 + Memory + DQN + Oracle (8 methods x 5 seeds x 150k) ---
    for s in TEST_SEEDS:
        # Dreamer side (GPU)
        _add_job("E1", "safe_dreamer", "safe_dreamer", s, args.main_steps, {**hp_sd, "use_safety": True, "imag_horizon": 15}, "persistent", est=15.0)
        _add_job("E1", "dreamer_wo_lag", "dreamer_wo_lag", s, args.main_steps, {**hp_sd, "use_safety": False, "imag_horizon": 15}, "persistent", est=15.0)
        _add_job("E1", "safe_dreamer_oracle", "safe_dreamer", s, args.main_steps, {**hp_sd, "use_safety": True, "imag_horizon": 15}, "oracle", est=15.5)

        # Model-free side (CPU) - exact symmetric hyperparameters!
        _add_job("E1", "ppo", "ppo", s, args.main_steps, hp_ppo, "persistent", est=5.0)
        _add_job("E1", "ppo_lag", "ppo_lag", s, args.main_steps, hp_ppo, "persistent", est=6.0)
        _add_job("E1", "recurrent_ppo", "recurrent_ppo", s, args.main_steps, hp_rppo, "persistent", est=8.0)
        _add_job("E1", "recurrent_ppo_lag", "recurrent_ppo_lag", s, args.main_steps, hp_rppo, "persistent", est=9.0)
        _add_job("E1", "dqn", "dqn", s, args.main_steps, hp_dqn, "persistent", est=5.0)

        # E1 Asymptotic 500k continuations (resume from 150k checkpoints -> +350k steps!)
        for m_asymp in ["ppo_lag", "recurrent_ppo_lag"]:
            base_dir = os.path.join(ROOT, "results_v2", "E1", m_asymp, f"seed{s}")
            _add_job(
                "E1_500k",
                m_asymp,
                m_asymp,
                s,
                args.asymp_steps,
                hp_rppo if "recurrent" in m_asymp else hp_ppo,
                "persistent",
                est=14.0,
                eval_freq=25_000,
                resume_from=os.path.join(base_dir, "ckpt", "final.zip"),
                depends_on=os.path.join(base_dir, "final_eval.json"),
            )

    # --- E3 Component Ablations (5 ablations x 5 seeds x 150k; w/o Lag reused from E1) ---
    for s in TEST_SEEDS:
        _add_job("E3", "wo_cost_weighting", "safe_dreamer", s, args.main_steps, {**hp_sd, "use_cost_weighting": False}, "persistent", est=15.0)
        _add_job("E3", "wo_risk_sampling", "safe_dreamer", s, args.main_steps, {**hp_sd, "risk_sample_ratio": 0.0}, "persistent", est=15.0)
        _add_job("E3", "fixed_lambda_1", "safe_dreamer", s, args.main_steps, {**hp_sd, "fixed_lagrange": 1.0}, "persistent", est=15.0)
        _add_job("E3", "mlp_encoder", "safe_dreamer", s, args.main_steps, {**hp_sd, "encoder_type": "mlp"}, "persistent", est=14.5)
        _add_job("E3", "wo_slot_tracking", "safe_dreamer", s, args.main_steps, dict(hp_sd), "distance_sorted", est=15.0)

    # --- E4 Imagination Horizon Scan (H in {3, 5, 10, 25} x 5 seeds; H=15 reused from E1) ---
    for H, est_h in [(25, 22.0), (10, 13.0), (5, 11.0), (3, 10.5)]:
        for s in TEST_SEEDS:
            _add_job("E4", f"H{H}", "safe_dreamer", s, args.main_steps, {**hp_sd, "imag_horizon": H}, "persistent", est=est_h)

    # --- E7 Scaffolded Warm-Start (5k expert counted inside 150k total budget!) + Pure BC 5k ---
    for s in TEST_SEEDS:
        _add_job("E7", "warmstart_5k", "safe_dreamer", s, args.main_steps, dict(hp_sd), "persistent", est=15.0, warmstart_steps=5000, warmstart_updates=400)
        _add_job("E7", "bc_5k", "bc_5k", s, 5000, {}, "persistent", est=0.5, demo_steps=5000)

    failed = run_job_pool(
        pool_jobs,
        num_gpus=4,
        slots_per_gpu=args.slots_per_gpu,
        cpu_slots=args.cpu_slots,
        job_spec_dir=os.path.join(ROOT, "jobs", "phase5_6_pool"),
    )
    print(f"[STAGE B DONE] Failed jobs: {len(failed)} -> {failed}", flush=True)

    # ==================== STAGE C: PHASE 6 EVALUATION SUITE ====================
    if not args.skip_eval:
        print("\n================ STAGE C: PHASE 6 FULL EVALUATION SUITE ================", flush=True)
        subprocess.run([sys.executable, "-u", os.path.join(ROOT, "scripts", "eval_suite_v2.py")], check=False)

    print(f"\n=== ALL STAGES COMPLETE in {(time.time()-t_all)/3600:.2f} hr ===", flush=True)


if __name__ == "__main__":
    main()
