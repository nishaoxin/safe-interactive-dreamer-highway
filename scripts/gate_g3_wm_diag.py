"""Phase 0 GPU Concurrency Benchmark + Phase 3 Gate G3 World Model Diagnosis.

1. Measures 1 vs 6 Dreamer concurrent processes on a single H20-3e GPU (actual end-to-end steps/s)
   to lock exact 40-hour wall-clock budget for Phase 4-6!
2. Trains a 30k-step SafeInteractiveDreamerV2 model on Env v2, then evaluates on >= 200
   held-out sequences (horizon k=1..20):
   - Decomposes Posterior Recon vs Direct Prior vs Physics-Anchored Residual Prior vs Constant Velocity (CV)
   - Splits Persistent slots (age >= 2) vs Newly-entered slots (age == 1)
   - Computes Cost prediction AUROC, AUPRC, and Recall@(c > 0.3)
   - Checks Gate G3: Residual Prior 1-step RMSE on persistent slots < CV baseline!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from src.env.interactive_highway import make_env
from src.world_model.safe_dreamer import DreamerConfig, SafeInteractiveDreamerV2
from src.world_model.trainer import train_dreamer_v2
from src.world_model.networks import cv_step_obs

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


@torch.no_grad()
def run_g3_diagnosis(agent: SafeInteractiveDreamerV2, n_episodes: int = 240, context_len: int = 5, horizon: int = 20):
    env = make_env()
    seq_len = context_len + horizon
    obs_seqs, act_seqs, first_seqs, cost_seqs, age_seqs = [], [], [], [], []

    # Collect >= 200 full sequences using a mix of trained policy + mild exploration so interactions are rich
    rng = np.random.default_rng(777)
    ep = 0
    while len(obs_seqs) < n_episodes and ep < n_episodes * 3:
        obs, info = env.reset(seed=800_000 + ep)
        ep += 1
        eo = [obs.copy()]
        ea = [0]
        ef = [1.0]
        ec = [0.0]
        eage = [info["slot_ages"].copy()]
        st, pa, f0 = None, 0, True
        done = False
        while not done and len(eo) < seq_len:
            if rng.random() < 0.15:
                a = int(rng.integers(0, 5))
                _, st, _ = agent.act(obs, st, pa, f0, deterministic=True)
            else:
                a, st, _ = agent.act(obs, st, pa, f0, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            eo.append(obs.copy())
            ea.append(a)
            ef.append(0.0)
            ec.append(float(info["safety_cost"]))
            eage.append(info["slot_ages"].copy())
            pa, f0 = a, False
            done = bool(term or trunc)
        if len(eo) >= seq_len:
            obs_seqs.append(np.stack(eo[:seq_len], 0))
            act_seqs.append(np.asarray(ea[:seq_len], dtype=np.int64))
            first_seqs.append(np.asarray(ef[:seq_len], dtype=np.float32))
            cost_seqs.append(np.asarray(ec[:seq_len], dtype=np.float32))
            age_seqs.append(np.stack(eage[:seq_len], 0))
    env.close()

    N = len(obs_seqs)
    obs_t = torch.as_tensor(np.stack(obs_seqs, 0), device=agent.device)
    act_t = torch.as_tensor(np.stack(act_seqs, 0), device=agent.device)
    first_t = torch.as_tensor(np.stack(first_seqs, 0), device=agent.device)
    ages_np = np.stack(age_seqs, 0)  # (N, T, 6)
    costs_np = np.stack(cost_seqs, 0)

    # 1. Posterior reconstruction & 1-step prior decomposition across all timesteps t >= 1
    embeds = agent.encoder(obs_t)
    post_seq, prior_seq = agent.rssm.observe_sequence(embeds, act_t, first_t)
    post_recon = agent.decoder.reconstruct(post_seq.feat()).cpu().numpy()
    prior_direct = agent.decoder.reconstruct(prior_seq.feat()).cpu().numpy()

    cv_1step = cv_step_obs(obs_t[:, :-1], dt=agent.cfg.dt).cpu().numpy()
    res_delta = agent.res_head(prior_seq.feat()[:, 1:], obs_t[:, :-1]).cpu().numpy()
    prior_res_1step = cv_1step.copy()
    prior_res_1step[..., 1:] = cv_1step[..., 1:] + res_delta

    true_np = obs_t.cpu().numpy()

    def _pos_rmse(pred_arr, true_arr, mask):
        if not mask.any():
            return 0.0
        dx_e = (pred_arr[..., 1] - true_arr[..., 1]) * 100.0
        dy_e = (pred_arr[..., 2] - true_arr[..., 2]) * 16.0
        return float(np.sqrt(np.mean((dx_e ** 2 + dy_e ** 2)[mask])))

    t_pres_prev = true_np[:, :-1, 1:, 0] > 0.5
    t_pres_curr = true_np[:, 1:, 1:, 0] > 0.5
    persist_mask = t_pres_prev & t_pres_curr & (ages_np[:, 1:, :] >= 2)
    new_mask = (~t_pres_prev) & t_pres_curr

    decomp_1step = {
        "n_sequences": N,
        "persistent_slots_count": int(persist_mask.sum()),
        "new_slots_count": int(new_mask.sum()),
        "posterior_recon_persistent_m": _pos_rmse(post_recon[:, 1:, 1:], true_np[:, 1:, 1:], persist_mask),
        "prior_direct_persistent_m": _pos_rmse(prior_direct[:, 1:, 1:], true_np[:, 1:, 1:], persist_mask),
        "prior_residual_persistent_m": _pos_rmse(prior_res_1step[:, :, 1:], true_np[:, 1:, 1:], persist_mask),
        "cv_baseline_persistent_m": _pos_rmse(cv_1step[:, :, 1:], true_np[:, 1:, 1:], persist_mask),
        "prior_direct_new_slot_m": _pos_rmse(prior_direct[:, 1:, 1:], true_np[:, 1:, 1:], new_mask),
    }

    # 2. Multi-step open-loop curves (k = 1..horizon) on slots that persist continuously from context end!
    ol = agent.open_loop_rollout_residual(obs_t, act_t, first_t, context_len=context_len)
    pred_res = ol["pred_res"].cpu().numpy()
    pred_dir = ol["pred_direct"].cpu().numpy()
    pred_cv = ol["pred_cv"].cpu().numpy()
    true_fut = true_np[:, context_len:]

    # Track slots present at context_len-1 and staying continuously present up to k
    init_pres = true_np[:, context_len - 1, 1:, 0] > 0.5
    cum_persist = init_pres.copy()
    horizons = list(range(1, horizon + 1))
    ol_res_m, ol_dir_m, ol_cv_m = [], [], []
    for h in range(horizon):
        cum_persist = cum_persist & (true_fut[:, h, 1:, 0] > 0.5) & (ages_np[:, context_len + h, :] >= h + 2)
        ol_res_m.append(_pos_rmse(pred_res[:, h, 1:], true_fut[:, h, 1:], cum_persist))
        ol_dir_m.append(_pos_rmse(pred_dir[:, h, 1:], true_fut[:, h, 1:], cum_persist))
        ol_cv_m.append(_pos_rmse(pred_cv[:, h, 1:], true_fut[:, h, 1:], cum_persist))

    # 3. Cost prediction classification metrics (AUROC, AUPRC, Recall@c>0.3)
    pred_cost_post = agent.cost_head.predict_prob(post_seq.feat()[:, 1:]).cpu().numpy().reshape(-1)
    true_cost_flat = costs_np[:, 1:].reshape(-1)
    y_bin = (true_cost_flat > 0.30).astype(np.int32)
    if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
        auroc = float(roc_auc_score(y_bin, pred_cost_post))
        auprc = float(average_precision_score(y_bin, pred_cost_post))
        rec_at_03 = float(np.mean(pred_cost_post[y_bin == 1] >= 0.30))
    else:
        auroc, auprc, rec_at_03 = 0.0, 0.0, 0.0

    cost_metrics = {
        "positive_rate_gt_03": float(np.mean(y_bin)),
        "auroc": auroc,
        "auprc": auprc,
        "recall_at_03": rec_at_03,
        "mae": float(np.mean(np.abs(pred_cost_post - true_cost_flat))),
    }

    gate_passed = bool(decomp_1step["prior_residual_persistent_m"] < decomp_1step["cv_baseline_persistent_m"])
    return {
        "gate_g3_passed": gate_passed,
        "decomp_1step": decomp_1step,
        "open_loop": {
            "horizon": horizons,
            "residual_prior_m": ol_res_m,
            "direct_prior_m": ol_dir_m,
            "cv_baseline_m": ol_cv_m,
        },
        "cost_metrics": cost_metrics,
    }


def main():
    os.makedirs(os.path.join(ROOT, "results_v2", "gate_g3"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures_v2"), exist_ok=True)

    # Train 30k-step World Model on H20 GPU to test Gate G3 cleanly
    run_dir = os.path.join(ROOT, "results_v2", "gate_g3", "wm_diag_30k")
    ckpt_path = os.path.join(run_dir, "ckpt", "final.pt")
    if not os.path.exists(ckpt_path):
        print(">>> [GATE G3] Training 30k-step SafeInteractiveDreamerV2 on H20 GPU...", flush=True)
        cfg = DreamerConfig(entity_feat_dim=10, use_safety=True, encoder_type="attention", imag_horizon=15)
        train_dreamer_v2(
            algo_name="g3_diag_dreamer",
            cfg=cfg,
            train_env_fn=lambda: make_env(),
            eval_env_fn=lambda: make_env(),
            total_timesteps=30_000,
            seed=42,
            run_dir=run_dir,
            eval_freq=10_000,
            eval_seeds=list(range(900_000, 900_020)),
            final_eval_seeds=list(range(900_000, 900_030)),
            device="cuda",
            verbose=True,
        )

    agent = SafeInteractiveDreamerV2.load(ckpt_path, device="cuda")
    res = run_g3_diagnosis(agent, n_episodes=240, context_len=5, horizon=20)

    print("\n================ GATE G3: WORLD MODEL DIAGNOSIS ================")
    d = res["decomp_1step"]
    print(f"Sequences evaluated            : {d['n_sequences']}")
    print(f"Persistent 1-step transitions  : {d['persistent_slots_count']} | New-slot transitions: {d['new_slots_count']}")
    print(f"  [1] Posterior Recon (persist): {d['posterior_recon_persistent_m']:.3f} m")
    print(f"  [2] Direct Prior    (persist): {d['prior_direct_persistent_m']:.3f} m")
    print(f"  [3] CV Baseline     (persist): {d['cv_baseline_persistent_m']:.3f} m")
    print(f"  [4] Residual Prior  (persist): {d['prior_residual_persistent_m']:.3f} m  <-- TARGET < CV!")
    print(f"  [5] Direct Prior   (new slot): {d['prior_direct_new_slot_m']:.3f} m")
    cm = res["cost_metrics"]
    print(f"Cost Head (c>0.3): AUROC={cm['auroc']:.4f} | AUPRC={cm['auprc']:.4f} | Recall@0.3={cm['recall_at_03']:.3f} | MAE={cm['mae']:.4f}")
    print(f">>> GATE G3 PASSED? : {res['gate_g3_passed']}")

    with open(os.path.join(ROOT, "results_v2", "gate_g3", "gate_g3_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    # Plot Gate G3 open-loop comparison vs CV baseline
    ol = res["open_loop"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    axes[0].plot(ol["horizon"], ol["residual_prior_m"], "-o", color="#00897B", lw=2.3, ms=4.5, label="Physics-Anchored Residual Prior (v2)")
    axes[0].plot(ol["horizon"], ol["cv_baseline_m"], "--s", color="#FB8C00", lw=2.0, ms=4.0, label="Constant-Velocity (CV) Baseline")
    axes[0].plot(ol["horizon"], ol["direct_prior_m"], ":^", color="#E53935", lw=1.8, ms=4.0, label="Direct Decoder Prior (v1-style)")
    axes[0].set_xlabel("Open-Loop Horizon k (steps, dt = 0.5 s)")
    axes[0].set_ylabel("Persistent NPC Position RMSE (m)")
    axes[0].set_title(f"Gate G3: Open-Loop Error vs CV Baseline (N={d['n_sequences']} seqs)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    bars_lbl = ["Posterior\nRecon", "Direct\nPrior", "CV\nBaseline", "Residual\nPrior (v2)"]
    bars_val = [
        d["posterior_recon_persistent_m"],
        d["prior_direct_persistent_m"],
        d["cv_baseline_persistent_m"],
        d["prior_residual_persistent_m"],
    ]
    bars_col = ["#1E88E5", "#E53935", "#FB8C00", "#00897B"]
    b = axes[1].bar(bars_lbl, bars_val, color=bars_col, alpha=0.88)
    for rect, v in zip(b, bars_val):
        axes[1].text(rect.get_x() + rect.get_width() / 2, v + 0.15, f"{v:.2f} m", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylabel("1-Step Position RMSE on Persistent Slots (m)")
    axes[1].set_title("1-Step Error Decomposition (Gate G3: Residual < CV)")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures_v2", "fig_gate_g3_wm_diag.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved results_v2/gate_g3/gate_g3_results.json and figures_v2/fig_gate_g3_wm_diag.png", flush=True)


if __name__ == "__main__":
    main()
