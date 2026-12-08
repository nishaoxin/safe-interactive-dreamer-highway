"""Generate Fig 11: Typical Success & Failure Case Studies (Rubric §3 requirement).

Uses the local trained `seed0` checkpoints on paired final test seeds (1_000_000..1_000_099):
- Panel A (Top): Typical SUCCESS Case (Seed 1000010) where Safe-Interactive Dreamer safely overtakes
  in heterogeneous traffic while both Dreamer (w/o Lag) and RecurrentPPO-Lag collide.
  Shows 3 key BEV snapshots + synchronized speed & safety-cost trajectories.
- Panel B (Bottom): Typical FAILURE Case of Safe-Interactive Dreamer (Seed 1000080), showing the exact
  pre-crash frames and a TIME-ALIGNED cost diagnosis:
    * true cost c(s_{t+1}) returned by env.step(a_t);
    * world-model 1-step-ahead (action-conditional prior) cost for the executed action a_t, i.e. the
      model's forecast of c(s_{t+1}) made at time t  -> this is the quantity the policy relies on;
    * cost-head estimate of the CURRENT posterior state s_t, plotted at the time of s_t.
  NOTE: the cost head is trained on (post_feat(o_t), c_t) where c_t is the cost of arriving at o_t
  (trainer.add_step(next_obs, ..., cost=c)). Its "current-state" output therefore estimates c(s_t), not
  c(s_{t+1}); comparing it with the env cost of the same loop iteration would create an artificial
  one-step offset. An extra rollout with RuleTTCShield on the same seed checks the shield counterfactual.
"""

from __future__ import annotations

import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from sb3_contrib import RecurrentPPO

import torch

from src.env.interactive_highway import make_env
from src.env.rule_agents import RuleTTCShield
from src.world_model.rssm import RSSMState
from src.world_model.safe_dreamer import SafeInteractiveDreamerV2

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans", "SimHei"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
ACT_CN = {"L-LC": "左变道", "IDLE": "保持", "R-LC": "右变道", "FAST": "加速", "SLOW": "减速"}
REASON_CN = {"unsafe_cut_in": "不安全切入", "rear_end_front": "追尾前车", "rear_ended_other_fault": "被追尾"}
plt.rcParams["axes.unicode_minus"] = False

STYLE_COLORS = {"conservative": "#43A047", "normal": "#1E88E5", "aggressive": "#E53935"}
ACTION_NAMES = {0: "L-LC", 1: "IDLE", 2: "R-LC", 3: "FAST", 4: "SLOW"}


def _snap(env) -> dict:
    base = env.unwrapped
    ego = base.vehicle
    ex, ey = float(ego.position[0]), float(ego.position[1])
    cars = []
    for v in base.road.vehicles:
        if v is ego:
            continue
        dx = float(v.position[0]) - ex
        if -48.0 <= dx <= 82.0:
            cars.append(
                {
                    "dx": dx,
                    "y": float(v.position[1]),
                    "speed": float(v.speed),
                    "style": getattr(v, "driving_style", "normal"),
                    "react": int(getattr(v, "reacting_state", 0)),
                }
            )
    return {"ex": ex, "ey": ey, "v": float(ego.speed), "crashed": bool(ego.crashed), "cars": cars}


@torch.no_grad()
def _ahead_costs(model, post) -> np.ndarray:
    """World-model 1-step-ahead prior cost c_hat(s_{t+1} | s_t, a) for every discrete action a."""
    A = model.cfg.action_dim
    st = RSSMState(
        deter=post.deter.repeat(A, 1),
        stoch=post.stoch.repeat(A, 1, 1),
        logits=post.logits.repeat(A, 1, 1),
    )
    nxt = model.rssm.img_step(st, torch.arange(A, device=model.device), deterministic=True)
    return model.cost_head.predict_prob(nxt.feat()).view(-1).cpu().numpy()


def _rollout(kind: str, model, seed: int, shield: RuleTTCShield | None = None):
    env = make_env(obs_mode="persistent")
    obs, _ = env.reset(seed=seed)
    snaps, ts, vs, true_cs, acts = [], [], [], [], []
    ahead_cs, ahead_all, state_est, state_t = [], [], [], []
    interventions = []
    done = False
    st, pa, f0 = None, 0, True
    ls, es = None, np.ones((1,), dtype=bool)
    ep_r, ep_lc = 0.0, 0
    crashed, ef, reason = False, False, "none"
    t_now = float(env.unwrapped.time)

    while not done:
        if kind == "dreamer":
            a, st, ai = model.act(obs, st, pa, f0, deterministic=True)
            c_all = _ahead_costs(model, st)
            state_est.append(float(ai.get("pred_cost", 0.0)))  # estimate of c(s_t)
            state_t.append(t_now)
        else:
            a, ls = model.predict(obs, state=ls, episode_start=es, deterministic=True)
            es = np.zeros((1,), dtype=bool)
            a = int(np.asarray(a).item())
            c_all = np.zeros(5, dtype=np.float32)
        a_pol = int(a)
        if shield is not None:
            a, inter = shield.filter_action(obs, a)
            if inter:
                interventions.append({"t_decision": t_now, "policy_action": ACTION_NAMES.get(a_pol), "shield_action": ACTION_NAMES.get(int(a))})
        obs, r, tm, tr, info = env.step(a)
        pa, f0 = a, False
        ep_r += float(r); ep_lc += int(info["lane_changed"])
        t_now = float(env.unwrapped.time)
        snaps.append(_snap(env))
        ts.append(t_now)
        vs.append(float(info["speed"]))
        true_cs.append(float(info["safety_cost"]))       # c(s_{t+1})
        ahead_cs.append(float(c_all[int(a)]))             # forecast of c(s_{t+1}) made at t
        ahead_all.append([float(x) for x in c_all])
        acts.append(ACTION_NAMES.get(int(a), str(a)))
        if info["crashed"]:
            crashed = True
            ef = bool(info["ego_fault_crash"])
            reason = str(info.get("crash_reason", "unknown"))
        done = tm or tr
    env.close()
    return {
        "seed": seed, "snaps": snaps, "t": ts, "v": vs, "true_c": true_cs, "ahead_c": ahead_cs,
        "ahead_all": ahead_all, "state_est": state_est, "state_t": state_t,
        "acts": acts, "ret": ep_r, "lc": ep_lc, "crashed": crashed, "ef": ef, "reason": reason,
        "interventions": interventions,
    }


def _draw_bev(ax, snap: dict, title: str, border_col: str):
    ax.set_facecolor("#262D35")
    ax.add_patch(patches.Rectangle((-48, -2.0), 130, 16.0, facecolor="#2F3740", zorder=0))
    ax.axhline(-2.0, color="#FFCA28", lw=1.6, zorder=1)
    ax.axhline(14.0, color="#FFCA28", lw=1.6, zorder=1)
    shift = -(snap["ex"] % 12.0)
    for ly in [2.0, 6.0, 10.0]:
        for x0 in np.arange(-52 + shift, 86, 12.0):
            ax.plot([x0, x0 + 5.0], [ly, ly], color="#CFD8DC", lw=1.0, alpha=0.6, zorder=1)
    for c in snap["cars"]:
        fc = STYLE_COLORS.get(c["style"], "#1E88E5")
        ec = "#FFEA00" if c["react"] == 1 else ("#B9F6CA" if c["react"] == -1 else "white")
        lw = 1.8 if c["react"] != 0 else 0.9
        ax.add_patch(patches.Rectangle((c["dx"] - 2.5, c["y"] - 1.0), 5.0, 2.0, facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
    ey = snap["ey"]
    ax.add_patch(patches.Rectangle((-2.5, ey - 1.05), 5.0, 2.1, facecolor="#00E5FF", edgecolor="#FF1744" if snap["crashed"] else "white", lw=2.0, zorder=4))
    if snap["crashed"]:
        ax.scatter([0.0], [ey], marker="*", s=260, color="#FF1744", edgecolors="#FFEA00", lw=1.0, zorder=6)
    ax.set_xlim(-45, 78); ax.set_ylim(-3.0, 15.0); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col); sp.set_linewidth(2.0)
    ax.set_title(title, fontsize=9.2, fontweight="bold", color="#102027", loc="left", pad=3)


def main():
    e1 = os.path.join(ROOT, "results_v2", "E1")
    sd = SafeInteractiveDreamerV2.load(os.path.join(e1, "safe_dreamer", "seed0", "ckpt", "final.pt"), device="cpu")
    wo = SafeInteractiveDreamerV2.load(os.path.join(e1, "dreamer_wo_lag", "seed0", "ckpt", "final.pt"), device="cpu")
    rp = RecurrentPPO.load(os.path.join(e1, "recurrent_ppo_lag", "seed0", "ckpt", "final.zip"), device="cpu")

    # 1. Success Case: paired seed 1000010
    suc_sd = _rollout("dreamer", sd, 1_000_010)
    suc_wo = _rollout("dreamer", wo, 1_000_010)
    suc_rp = _rollout("rppo", rp, 1_000_010)
    print(f"[SUCCESS Seed 1000010] SD: ret={suc_sd['ret']:.1f}, lc={suc_sd['lc']}, cr={suc_sd['crashed']} | "
          f"WO: ret={suc_wo['ret']:.1f}, cr={suc_wo['crashed']} ({suc_wo['reason']}) | "
          f"RP: ret={suc_rp['ret']:.1f}, cr={suc_rp['crashed']} ({suc_rp['reason']})", flush=True)

    # 2. Failure Case: Seed 1000080 (unsafe_cut_in after two consecutive left lane changes)
    fail_sd = _rollout("dreamer", sd, 1_000_080)
    fail_sh = _rollout("dreamer", sd, 1_000_080, shield=RuleTTCShield())
    k = len(fail_sd["t"]) - 2  # critical step: the transition right before the crash step
    print(f"[FAILURE Seed {fail_sd['seed']}] SD: t_crash={fail_sd['t'][-1]:.1f}s, ret={fail_sd['ret']:.1f}, "
          f"reason={fail_sd['reason']} | critical a={fail_sd['acts'][k]} @t={fail_sd['t'][k]:.1f}s: "
          f"1-step-ahead pred={fail_sd['ahead_c'][k]:.3f} vs true={fail_sd['true_c'][k]:.2f} | "
          f"+RuleTTC: ret={fail_sh['ret']:.1f}, crashed={fail_sh['crashed']}, first veto={fail_sh['interventions'][:1]}", flush=True)

    # Save structured case study JSON for exact citation in Report v2
    case_meta = {
        "success": {
            "seed": 1_000_010,
            "sd_ret": suc_sd["ret"], "sd_lc": suc_sd["lc"], "sd_crashed": suc_sd["crashed"], "sd_len": len(suc_sd["snaps"]),
            "wo_ret": suc_wo["ret"], "wo_crashed": suc_wo["crashed"], "wo_reason": suc_wo["reason"], "wo_t_crash": suc_wo["t"][-1],
            "rp_ret": suc_rp["ret"], "rp_crashed": suc_rp["crashed"], "rp_reason": suc_rp["reason"], "rp_t_crash": suc_rp["t"][-1],
        },
        "failure": {
            "seed": fail_sd["seed"],
            "sd_ret": fail_sd["ret"], "sd_lc": fail_sd["lc"], "sd_reason": fail_sd["reason"],
            "sd_t_crash": fail_sd["t"][-1], "sd_steps": len(fail_sd["snaps"]),
            "crash_speed": fail_sd["v"][-1],
            "critical_step": {
                "t_decision": fail_sd["t"][k] - 0.5, "t_outcome": fail_sd["t"][k], "action": fail_sd["acts"][k],
                "wm_1step_ahead_pred_cost": fail_sd["ahead_c"][k], "true_cost": fail_sd["true_c"][k],
            },
            "previous_step_LLC_ahead_pred_cost": fail_sd["ahead_all"][k - 1][0],
            "previous_step_action": fail_sd["acts"][k - 1],
            "state_estimate_check": {
                "note": "cost-head estimate of current posterior state vs true cost of that same state",
                "t_state": fail_sd["t"][k], "pred": fail_sd["state_est"][k + 1], "true": fail_sd["true_c"][k],
            },
            "with_rule_ttc_shield": {
                "ret": fail_sh["ret"], "crashed": fail_sh["crashed"], "steps": len(fail_sh["t"]),
                "first_interventions": fail_sh["interventions"][:3], "n_interventions": len(fail_sh["interventions"]),
            },
        },
    }
    with open(os.path.join(ROOT, "results_v2", "case_studies_v2.json"), "w", encoding="utf-8") as f:
        json.dump(case_meta, f, indent=2, ensure_ascii=False)

    # Build rich 2-row x 4-col composite figure
    fig = plt.figure(figsize=(15.0, 7.6), dpi=200)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 4, width_ratios=[1.15, 1.15, 1.15, 1.35], hspace=0.45, wspace=0.22, left=0.03, right=0.97, top=0.90, bottom=0.08)

    fig.suptitle(
        "典型成功案例与失败案例（青色 = 自车，红 = 激进车，蓝 = 普通车，绿 = 保守车）",
        fontsize=13.2, fontweight="bold", color="#0F2942", y=0.97,
    )

    # --- ROW 1: SUCCESS CASE (Seed 1000010) ---
    n_s = len(suc_sd["snaps"])
    s_idxs = [min(5, n_s - 1), min(18, n_s - 1), min(38, n_s - 1)]
    for col_i, idx in enumerate(s_idxs):
        ax = fig.add_subplot(gs[0, col_i])
        _draw_bev(
            ax, suc_sd["snaps"][idx],
            f"A{col_i+1}. 成功案例（种子 1000010，t = {suc_sd['t'][idx]:.1f} s）\n动作：{ACT_CN.get(suc_sd['acts'][idx], suc_sd['acts'][idx])} | v = {suc_sd['v'][idx]:.1f} m/s | 代价 {suc_sd['true_c'][idx]:.2f}",
            border_col="#009E73",
        )

    ax_s = fig.add_subplot(gs[0, 3])
    ax_s.plot(suc_sd["t"], suc_sd["v"], "-o", ms=2.5, lw=2.2, color="#009E73", label=f"Safe-Dreamer（安全通过，回报 {suc_sd['ret']:.1f}）")
    ax_s.plot(suc_wo["t"], suc_wo["v"], "--s", ms=2.5, lw=1.9, color="#E69F00", label=f"无约束 Dreamer（{suc_wo['t'][-1]:.1f} s 碰撞）")
    ax_s.plot(suc_rp["t"], suc_rp["v"], ":^", ms=2.5, lw=1.9, color="#CC79A7", label=f"RecPPO-Lag（{suc_rp['t'][-1]:.1f} s 碰撞）")
    ax_s.scatter([suc_wo["t"][-1]], [suc_wo["v"][-1]], marker="X", s=90, color="#D55E00", zorder=5)
    ax_s.scatter([suc_rp["t"][-1]], [suc_rp["v"][-1]], marker="X", s=90, color="#882255", zorder=5)
    ax_s.set_xlabel("时间（s）", fontsize=10, fontweight="bold")
    ax_s.set_ylabel("自车车速（m/s）", fontsize=10, fontweight="bold")
    ax_s.set_title("A4. 同一场景下三种方法的车速", fontsize=10.2, fontweight="bold", color="#0F2942")
    ax_s.grid(True, alpha=0.25); ax_s.legend(fontsize=8.0, loc="lower right")
    ax_s.spines["top"].set_visible(False); ax_s.spines["right"].set_visible(False)

    # --- ROW 2: FAILURE CASE (Safe-Dreamer Ego-Fault Crash) ---
    n_f = len(fail_sd["snaps"])
    f_idxs = [max(0, n_f - 4), max(0, n_f - 2), n_f - 1]
    f_tags = ["第 1 次左变道（碰撞前 1.5 s）", "第 2 次左变道（碰撞前 0.5 s）", f"碰撞（{REASON_CN.get(fail_sd['reason'], fail_sd['reason'])}）"]
    for col_i, (idx, ftag) in enumerate(zip(f_idxs, f_tags)):
        ax = fig.add_subplot(gs[1, col_i])
        _draw_bev(
            ax, fail_sd["snaps"][idx],
            f"B{col_i+1}. {ftag}\n动作：{ACT_CN.get(fail_sd['acts'][idx], fail_sd['acts'][idx])} | v = {fail_sd['v'][idx]:.1f} m/s | 代价 {fail_sd['true_c'][idx]:.2f}",
            border_col="#D55E00" if col_i == 2 else "#E69F00",
        )

    ax_f = fig.add_subplot(gs[1, 3])
    ax_f.plot(fail_sd["t"], fail_sd["true_c"], "-o", ms=3.5, lw=2.2, color="#D55E00", label="真实代价")
    ax_f.plot(fail_sd["t"], fail_sd["ahead_c"], "--s", ms=3.5, lw=2.0, color="#0072B2", label="世界模型对所选动作的 1 步前瞻预测")
    ax_f.plot(fail_sd["state_t"], fail_sd["state_est"], ":", marker="^", ms=3.0, lw=1.4, color="#56B4E9", label="代价头对当前状态的估计")
    ax_f.plot(fail_sh["t"], fail_sh["true_c"], "-", lw=1.4, color="#009E73", alpha=0.85, label=f"加 TTC 护盾后的真实代价（无碰撞，回报 {fail_sh['ret']:.1f}）")
    ax_f.axhline(0.04, color="#999999", ls=":", lw=1.2, label="安全预算 d = 0.040")
    tk, ck, pk = fail_sd["t"][k], fail_sd["true_c"][k], fail_sd["ahead_c"][k]
    ax_f.annotate(f"第 2 次左变道：预测 {pk:.3f}\n实际 {ck:.2f}", xy=(tk, pk), xytext=(tk - 5.6, 0.40), fontsize=8.4,
                  fontweight="bold", color="#0072B2", arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.1))
    ax_f.set_xlim(max(0.0, fail_sd["t"][-1] - 8.0), fail_sd["t"][-1] + 0.5)
    ax_f.set_xlabel("时间（s）", fontsize=10, fontweight="bold")
    ax_f.set_ylabel("安全代价 [0, 1]", fontsize=10, fontweight="bold")
    ax_f.set_title(f"B4. 失败案例（种子 {fail_sd['seed']}）：预测与真实代价对比", fontsize=10.2, fontweight="bold", color="#0F2942")
    ax_f.set_ylim(-0.05, 1.62); ax_f.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax_f.grid(True, alpha=0.25); ax_f.legend(fontsize=7.0, loc="upper left", framealpha=0.95)
    ax_f.spines["top"].set_visible(False); ax_f.spines["right"].set_visible(False)

    out_path = os.path.join(ROOT, "figures_v2", "fig11_case_studies_v2.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
