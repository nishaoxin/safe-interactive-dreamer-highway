"""Render the v2 demo MP4 videos (pure Matplotlib bird's-eye view, Chinese overlays).

All videos are H.264/yuv420p (PowerPoint-compatible) and written to `videos_v2/`:

1. demo_comparison_v2.mp4        同一测试场景（种子 1000010）：本文 / 无约束 Dreamer / RecurrentPPO-Lag
2. imagination_vs_reality_v2.mp4 世界模型 15 步纯开环想象 vs 恒速外推 vs 现实，附代价曲线
3. demo_ood_aggr70_shield_v2.mp4 70% 激进车：本文 + TTC 护盾 vs 无约束 PPO
4. demo_failure_shield_v2.mp4    失败案例（种子 1000080）：本文无护盾（连续两次左变道后碰撞） vs 加 TTC 护盾
5. demo_risk_awareness_v2.mp4    本文策略单独驾驶 + 实时代价曲线（真实代价 / 代价头估计 / 1 步前瞻预测）
6. demo_noise_robustness_v2.mp4  强传感器噪声：本文 vs IDM+MOBIL 规则
7. demo_vs_ppolag_v2.mp4         标准车流：本文 vs PPO-Lag（约束后的无模型策略只敢跟车）
8. demo_dense_shield_v2.mp4      高密度车流（40 辆）：本文无护盾 vs 加 TTC 护盾

Every 10 Hz highway-env physics sub-step is rendered (5 frames per 0.5 s decision). Closed-loop videos play at
20 fps (2x real time); video 2 plays at 10 fps (real time).

Usage:
    python scripts/render_videos_v2.py              # all videos
    python scripts/render_videos_v2.py 4 5          # only the given video numbers
"""

from __future__ import annotations

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO

from src.env.interactive_highway import make_env
from src.env.rule_agents import IDMMOBILSameObsAgent, RuleTTCShield
from src.world_model.rssm import RSSMState
from src.world_model.safe_dreamer import SafeInteractiveDreamerV2

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans", "SimHei"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

ACTION_NAMES = {0: "左变道", 1: "保持", 2: "右变道", 3: "加速", 4: "减速"}
REASON_CN = {"unsafe_cut_in": "不安全切入", "rear_end_front": "追尾前车", "rear_ended_other_fault": "被后车追尾"}
STYLE_COLORS = {"conservative": "#43A047", "normal": "#1E88E5", "aggressive": "#E53935"}
LEGEND = "青 = 自车　红 = 激进车　蓝 = 普通车　绿 = 保守车"

SUBSTEPS = 5          # 10 Hz physics / 2 Hz policy -> 5 simulator frames per decision step
PLAYBACK = 2.0
VIDEO_FPS = int(round(SUBSTEPS / 0.5 * PLAYBACK))  # = 20 fps (2x real time)


def _fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf[..., :3].copy()


def _snapshot_road(env) -> dict:
    base = env.unwrapped
    ego = base.vehicle
    ex, ey = float(ego.position[0]), float(ego.position[1])
    cars = []
    for v in base.road.vehicles:
        if v is ego:
            continue
        dx = float(v.position[0]) - ex
        if -55.0 <= dx <= 95.0:
            cars.append({
                "dx": dx, "y": float(v.position[1]), "speed": float(v.speed),
                "style": getattr(v, "driving_style", "normal"),
                "react": int(getattr(v, "reacting_state", 0)), "crashed": bool(v.crashed),
            })
    return {"ego_x": ex, "ego_y": ey, "ego_v": float(ego.speed), "ego_crashed": bool(ego.crashed), "cars": cars}


def _draw_highway_panel(ax, snap: dict, title: str, border_col: str, title_col: str, title_size: float = 10.0):
    ax.set_facecolor("#262D35")
    ax.add_patch(patches.Rectangle((-55, -2.0), 150, 16.0, facecolor="#2F3740", edgecolor="none", zorder=0))
    ax.axhline(-2.0, color="#FFCA28", lw=2.0, zorder=1)
    ax.axhline(14.0, color="#FFCA28", lw=2.0, zorder=1)
    shift = -(snap["ego_x"] % 12.0)
    for ly in [2.0, 6.0, 10.0]:
        for x0 in np.arange(-60 + shift, 100, 12.0):
            ax.plot([x0, x0 + 5.5], [ly, ly], color="#CFD8DC", lw=1.2, alpha=0.65, zorder=1)

    for c in snap["cars"]:
        fc = STYLE_COLORS.get(c["style"], "#1E88E5")
        ec = "#FFEA00" if c["react"] == 1 else ("#B9F6CA" if c["react"] == -1 else "white")
        lw = 2.2 if c["react"] != 0 else 1.0
        ax.add_patch(patches.Rectangle((c["dx"] - 2.5, c["y"] - 1.0), 5.0, 2.0, facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
        if c["react"] == 1:
            ax.text(c["dx"], c["y"] + 1.4, "阻挡", color="#FFEA00", fontsize=7.6, fontweight="bold", ha="center", va="bottom", zorder=5)
        elif c["react"] == -1:
            ax.text(c["dx"], c["y"] + 1.4, "让行", color="#B9F6CA", fontsize=7.6, fontweight="bold", ha="center", va="bottom", zorder=5)

    ey = snap["ego_y"]
    ec_ego = "#FF1744" if snap["ego_crashed"] else "white"
    ax.add_patch(patches.Rectangle((-2.5, ey - 1.05), 5.0, 2.1, facecolor="#00E5FF", edgecolor=ec_ego, lw=2.2, zorder=4))
    ax.text(0.0, ey, "自车", color="#0B192C", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=5)
    if snap["ego_crashed"]:
        ax.scatter([0.0], [ey], marker="*", s=380, color="#FF1744", edgecolors="#FFEA00", linewidths=1.2, zorder=6)

    ax.set_xlim(-52, 92)
    ax.set_ylim(-3.2, 15.2)
    ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(2.5)
    ax.set_title(title, color=title_col, fontsize=title_size, fontweight="bold", loc="left", pad=4)


@torch.no_grad()
def _ahead_cost(model, post, a: int) -> float:
    """World-model 1-step-ahead prior cost for the chosen action."""
    nxt = model.rssm.img_step(RSSMState(deter=post.deter, stoch=post.stoch, logits=post.logits),
                              torch.as_tensor([int(a)], device=model.device), deterministic=True)
    return float(model.cost_head.predict_prob(nxt.feat()).view(-1)[0])


def _rollout_snaps(kind: str, model, seed: int, env_kwargs: dict, rule_shield=None):
    """Roll out one paired test episode, capturing every 10 Hz physics frame.

    The `_automatic_rendering` hook (called by `AbstractEnv._simulate` between sub-steps) only records
    positions; it does not touch dynamics or RNG, so trajectories are identical to evaluation.
    Returns `subs[t]` = SUBSTEPS snapshots covering decision step t (last one == snaps[t]).
    """
    env = make_env(**env_kwargs)
    obs, info = env.reset(seed=seed)
    _sub_buf: list[dict] = []
    env.unwrapped._automatic_rendering = lambda: _sub_buf.append(_snapshot_road(env))
    snaps, meta, obs_list, act_list, first_list, cost_list = [], [], [obs.copy()], [0], [1.0], [0.0]
    subs: list[list[dict]] = []
    snaps.append(_snapshot_road(env))
    done = False
    st, pa, f0 = None, 0, True
    lstm_states = None
    ep_start = np.ones((1,), dtype=bool)
    ep_r, ep_lc = 0.0, 0
    crashed = False
    n_inter = 0

    while not done:
        ahead_c, state_c = 0.0, 0.0
        if kind == "dreamer":
            act, st, a_info = model.act(obs, st, pa, f0, deterministic=True)
            state_c = float(a_info.get("pred_cost", 0.0))
        elif kind == "rppo":
            act, lstm_states = model.predict(obs, state=lstm_states, episode_start=ep_start, deterministic=True)
            ep_start = np.zeros((1,), dtype=bool)
            act = int(np.asarray(act).item())
        elif kind == "rule":
            act = int(model.act(env, obs))
        else:
            act, _ = model.predict(obs, deterministic=True)
            act = int(np.asarray(act).item())

        pol_act = int(act)
        inter = False
        if rule_shield is not None:
            act, inter = rule_shield.filter_action(obs, act)
            n_inter += int(inter)
        if kind == "dreamer":
            ahead_c = _ahead_cost(model, st, act)

        _sub_buf.clear()
        obs, r, term, trunc, info = env.step(act)
        pa, f0 = act, False
        ep_r += float(r)
        ep_lc += int(info["lane_changed"])
        if info["crashed"]:
            crashed = True

        obs_list.append(obs.copy())
        act_list.append(act)
        first_list.append(0.0)
        cost_list.append(float(info["safety_cost"]))
        snaps.append(_snapshot_road(env))
        step_subs = list(_sub_buf) + [snaps[-1]]
        if len(step_subs) < SUBSTEPS:
            step_subs += [snaps[-1]] * (SUBSTEPS - len(step_subs))
        subs.append(step_subs[-SUBSTEPS:])
        meta.append({
            "t": float(env.unwrapped.time),
            "act": ACTION_NAMES.get(int(act), str(act)),
            "pol_act": ACTION_NAMES.get(pol_act, str(pol_act)),
            "speed": float(info["speed"]),
            "cost": float(info["safety_cost"]),
            "state_c": state_c,
            "ahead_c": ahead_c,
            "ret": ep_r,
            "crashed": bool(info["crashed"]),
            "reason": REASON_CN.get(str(info.get("crash_reason", "")), str(info.get("crash_reason", ""))),
            "inter": bool(inter),
            "n_inter": n_inter,
            "lc": ep_lc,
        })
        done = bool(term or trunc)
    env.close()
    return snaps[1:], meta, obs_list, act_list, first_list, cost_list, crashed, subs


def _write_mp4(path: str, frames: list[np.ndarray], fps: int = 4) -> None:
    fixed = []
    for fr in frames:
        h, w = fr.shape[:2]
        fixed.append(fr[: h - (h % 2), : w - (w % 2)])
    imageio.mimsave(path, fixed, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1)
    print(f"Saved video: {path} ({len(fixed)} frames, {fixed[0].shape[1]}x{fixed[0].shape[0]})", flush=True)


def _status(mt: dict) -> str:
    if mt["crashed"]:
        return f"碰撞：{mt['reason']}"
    if mt["inter"]:
        return f"护盾否决：{mt['pol_act']} → {mt['act']}"
    return "安全"


def _row_title(name: str, mt: dict) -> str:
    return (f"{name}　|　动作：{mt['act']}　车速 {mt['speed']:4.1f} m/s　代价 {mt['cost']:.2f}　"
            f"回报 {mt['ret']:5.1f}　变道 {mt['lc']} 次　【{_status(mt)}】")


def render_rows(rows, header: str, seed: int, out_path: str, row_h: float = 2.45):
    """Generic synchronized N-row comparison. rows = [(name, colour, kind, model, env_kw, shield)]."""
    rolled = []
    for name, col, kind, model, env_kw, shield in rows:
        s, m, *_, sub = _rollout_snaps(kind, model, seed, env_kw, rule_shield=shield)
        rolled.append((name, col, sub, m))
        last = m[-1]
        print(f"  [{name}] steps={len(m)} ret={last['ret']:.1f} crashed={last['crashed']} lc={last['lc']} inter={last['n_inter']}", flush=True)
    T = max(len(r[3]) for r in rolled)
    n = len(rolled)
    frames = []
    for t in range(T):
        for j in range(SUBSTEPS):
            fig, axes = plt.subplots(n, 1, figsize=(11.2, row_h * n + 0.0), dpi=110)
            axes = np.atleast_1d(axes)
            fig.patch.set_facecolor("#11161C")
            fig.suptitle(
                f"{header}　|　种子 {seed}　|　第 {t+1}/{T} 步（t = {t*0.5 + (j+1)*0.1:.1f} s，{PLAYBACK:.0f} 倍速）　|　{LEGEND}",
                color="white", fontsize=10.6, fontweight="bold", y=0.985,
            )
            for ax, (name, col, subs, mts) in zip(axes, rolled):
                idx = min(t, len(subs) - 1)
                jj = j if t < len(subs) else SUBSTEPS - 1
                mt = mts[idx]
                _draw_highway_panel(
                    ax, subs[idx][jj], _row_title(name, mt),
                    border_col="#FF5252" if mt["crashed"] else ("#FFCA28" if mt["inter"] else col),
                    title_col="#FF8A80" if mt["crashed"] else ("#FFCA28" if mt["inter"] else "#E0F2F1"),
                )
            top = 1.0 - 0.55 / (row_h * n)
            fig.subplots_adjust(left=0.02, right=0.98, top=top, bottom=0.03, hspace=0.32)
            frames.append(_fig_to_rgb(fig))
            plt.close(fig)
    frames.extend([frames[-1]] * int(2.0 * VIDEO_FPS))
    _write_mp4(out_path, frames, fps=VIDEO_FPS)


@torch.no_grad()
def render_imagination_vs_reality(sd_agent, seed: int, out_path: str):
    snaps_sd, _, obs_list, act_list, first_list, cost_list, _, subs_sd = _rollout_snaps(
        "dreamer", sd_agent, seed, dict(obs_mode="persistent"))
    ctx, H = 5, 15
    start = min(max(0, len(obs_list) - (ctx + H) - 1), 10)
    obs_w = np.stack(obs_list[start : start + ctx + H], 0)
    act_w = np.asarray(act_list[start : start + ctx + H], dtype=np.int64)
    fst_w = np.asarray(first_list[start : start + ctx + H], dtype=np.float32)
    fst_w[0] = 1.0
    cost_w = np.asarray(cost_list[start : start + ctx + H], dtype=np.float32)

    obs_t = torch.as_tensor(obs_w, device=sd_agent.device).unsqueeze(0)
    act_t = torch.as_tensor(act_w, device=sd_agent.device).unsqueeze(0)
    fst_t = torch.as_tensor(fst_w, device=sd_agent.device).unsqueeze(0)
    ol = sd_agent.open_loop_rollout_residual(obs_t, act_t, fst_t, context_len=ctx)
    pred_res = ol["pred_res"][0].cpu().numpy()
    pred_cv = ol["pred_cv"][0].cpu().numpy()
    pred_cost = ol["pred_cost"][0].cpu().numpy()
    true_fut = obs_w[ctx:]
    true_cost = cost_w[ctx:]

    prev_true = np.concatenate([obs_w[ctx - 1 : ctx], true_fut], 0)
    prev_res = np.concatenate([obs_w[ctx - 1 : ctx], pred_res], 0)
    prev_cv = np.concatenate([obs_w[ctx - 1 : ctx], pred_cv], 0)

    def _xy(arr, k_, s_, a_):
        p0, p1 = arr[k_, s_], arr[k_ + 1, s_]
        if p0[0] < 0.5:
            p0 = p1
        return ((1 - a_) * p0[1] + a_ * p1[1]) * 100.0, ((1 - a_) * p0[2] + a_ * p1[2]) * 16.0

    frames = []
    for k, j in [(k_, j_) for k_ in range(H) for j_ in range(SUBSTEPS)]:
        alpha = (j + 1) / SUBSTEPS
        fig = plt.figure(figsize=(11.4, 6.6), dpi=110)
        fig.patch.set_facecolor("#11161C")
        gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.45, 0.95], hspace=0.42, left=0.07, right=0.97, top=0.93, bottom=0.08)

        ax0 = fig.add_subplot(gs[0])
        snap_idx = max(0, min(start + ctx + k - 1, len(snaps_sd) - 1))
        _draw_highway_panel(
            ax0, subs_sd[snap_idx][j],
            f"现实（真实仿真）　|　纯开环想象第 k = {k+1}/{H} 步（t = +{(k+1)*0.5:.1f} s，想象过程中不再看真实观测）",
            border_col="#00BFA5", title_col="#E0F2F1",
        )

        ax1 = fig.add_subplot(gs[1])
        ax1.set_facecolor("#1B222A")
        for ly in [-6, -2, 2, 6]:
            ax1.axhline(ly, color="#556270", ls="--", lw=0.8, alpha=0.6)
        ax1.add_patch(patches.Rectangle((-2.5, -1.0), 5.0, 2.0, facecolor="#00E5FF", edgecolor="white", lw=1.4, label="自车"))

        errs_res, errs_cv = [], []
        first_npc = True
        for s_i in range(1, 9):
            if true_fut[k, s_i, 0] > 0.5:
                ktx, kty = true_fut[k, s_i, 1] * 100.0, true_fut[k, s_i, 2] * 16.0
                krx, kry = pred_res[k, s_i, 1] * 100.0, pred_res[k, s_i, 2] * 16.0
                kcx, kcy = pred_cv[k, s_i, 1] * 100.0, pred_cv[k, s_i, 2] * 16.0
                tx, ty = _xy(prev_true, k, s_i, alpha)
                rx, ry = _xy(prev_res, k, s_i, alpha)
                cx, cy = _xy(prev_cv, k, s_i, alpha)
                if -45 <= ktx <= 85:
                    ax1.add_patch(patches.Rectangle((tx - 2.5, ty - 1.0), 5.0, 2.0, facecolor="#4CAF50", alpha=0.85, edgecolor="white", lw=1.0, label="他车真实位置" if first_npc else None))
                    ax1.add_patch(patches.Rectangle((rx - 2.5, ry - 1.0), 5.0, 2.0, facecolor="none", edgecolor="#FFCA28", lw=2.2, label="世界模型想象" if first_npc else None))
                    ax1.scatter([cx], [cy], marker="x", color="#FF7043", s=60, linewidths=2.0, label="恒速外推（CV）" if first_npc else None)
                    first_npc = False
                    errs_res.append(np.hypot(krx - ktx, kry - kty))
                    errs_cv.append(np.hypot(kcx - ktx, kcy - kty))

        ax1.set_xlim(-45, 85); ax1.set_ylim(-10, 10)
        ax1.set_xlabel("相对自车的纵向距离 dx（m）", color="white", fontsize=9.2)
        ax1.set_ylabel("横向 dy（m）", color="white", fontsize=9.2)
        ax1.tick_params(colors="white", labelsize=8.5)
        er_m = float(np.mean(errs_res)) if errs_res else 0.0
        ec_m = float(np.mean(errs_cv)) if errs_cv else 0.0
        ax1.set_title(f"想象 vs 现实（以自车为中心）　|　平均位置误差：世界模型 {er_m:.2f} m　vs　恒速外推 {ec_m:.2f} m",
                      color="#FFCA28", fontsize=10.0, fontweight="bold", loc="left")
        ax1.legend(loc="upper right", fontsize=8.6, facecolor="#263238", labelcolor="white", ncol=4)

        ax2 = fig.add_subplot(gs[2])
        ax2.set_facecolor("#1B222A")
        ks = np.arange(1, H + 1)
        ax2.plot(ks, true_cost, "-o", color="#4CAF50", lw=2.0, ms=4.5, label="真实安全代价")
        ax2.plot(ks[: k + 1], pred_cost[: k + 1], "-s", color="#FFCA28", lw=2.2, ms=4.5, label="想象中的代价（开环）")
        ax2.axvline(k + 1, color="#00E5FF", ls=":", lw=1.5)
        ax2.set_xlim(1, H); ax2.set_ylim(-0.05, max(0.5, float(max(true_cost.max(), pred_cost.max())) + 0.12))
        ax2.set_xlabel("开环想象步数 k（每步 0.5 s）", color="white", fontsize=9.2)
        ax2.set_ylabel("安全代价", color="white", fontsize=9.2)
        ax2.tick_params(colors="white", labelsize=8.5)
        ax2.grid(True, alpha=0.22, color="white")
        ax2.legend(loc="upper right", fontsize=8.6, facecolor="#263238", labelcolor="white")

        frames.append(_fig_to_rgb(fig))
        plt.close(fig)

    fps_rt = int(round(SUBSTEPS / 0.5))
    frames.extend([frames[-1]] * (3 * fps_rt))
    _write_mp4(out_path, frames, fps=fps_rt)


def render_risk_awareness(sd_agent, seed: int, out_path: str, env_kw: dict | None = None, title: str = "风险感知"):
    """Single agent + live cost curves: true cost, cost-head estimate of the current state, 1-step-ahead forecast."""
    env_kw = env_kw or dict(obs_mode="persistent")
    _, m, *_, subs = _rollout_snaps("dreamer", sd_agent, seed, env_kw)
    T = len(m)
    ts = np.array([x["t"] for x in m])
    true_c = np.array([x["cost"] for x in m])
    ahead_c = np.array([x["ahead_c"] for x in m])
    # cost-head estimate made at step t+1 refers to the state reached after step t -> align to ts[t]
    state_c = np.array([x["state_c"] for x in m][1:] + [np.nan])
    speed = np.array([x["speed"] for x in m])
    print(f"  [risk] steps={T} ret={m[-1]['ret']:.1f} crashed={m[-1]['crashed']} max_cost={true_c.max():.2f}", flush=True)

    frames = []
    for t in range(T):
        for j in range(SUBSTEPS):
            mt = m[t]
            fig = plt.figure(figsize=(11.2, 6.4), dpi=110)
            fig.patch.set_facecolor("#11161C")
            gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[2.3, 1.0], hspace=0.38, wspace=0.22,
                                  left=0.06, right=0.97, top=0.90, bottom=0.09)
            fig.suptitle(f"{title}　|　种子 {seed}　|　第 {t+1}/{T} 步（t = {t*0.5 + (j+1)*0.1:.1f} s，{PLAYBACK:.0f} 倍速）　|　{LEGEND}",
                         color="white", fontsize=10.6, fontweight="bold", y=0.975)
            ax0 = fig.add_subplot(gs[0, :])
            _draw_highway_panel(ax0, subs[t][j], _row_title("Safe-Interactive Dreamer（本文）", mt),
                                border_col="#FF5252" if mt["crashed"] else "#00BFA5",
                                title_col="#FF8A80" if mt["crashed"] else "#E0F2F1")

            ax1 = fig.add_subplot(gs[1, 0])
            ax1.set_facecolor("#1B222A")
            ax1.plot(ts[: t + 1], true_c[: t + 1], "-o", color="#4CAF50", lw=2.0, ms=3.5, label="真实安全代价")
            ax1.plot(ts[: t + 1], ahead_c[: t + 1], "--s", color="#FFCA28", lw=1.8, ms=3.2, label="世界模型：执行该动作后的 1 步前瞻预测")
            ax1.plot(ts[: t], state_c[: t], ":^", color="#4FC3F7", lw=1.4, ms=3.0, label="代价头：对当前状态的估计")
            ax1.axhline(0.04, color="#B0BEC5", ls=":", lw=1.0, label="安全预算 d = 0.04")
            ax1.set_xlim(0, max(30.5, ts[-1] + 0.5)); ax1.set_ylim(-0.05, 1.08)
            ax1.set_xlabel("时间（s）", color="white", fontsize=9.2)
            ax1.set_ylabel("安全代价", color="white", fontsize=9.2)
            ax1.tick_params(colors="white", labelsize=8.5)
            ax1.grid(True, alpha=0.2, color="white")
            ax1.legend(loc="upper left", fontsize=8.0, facecolor="#263238", labelcolor="white")
            ax1.set_title("模型“觉得”有多危险 vs 实际有多危险", color="#FFCA28", fontsize=10, fontweight="bold", loc="left")

            ax2 = fig.add_subplot(gs[1, 1])
            ax2.set_facecolor("#1B222A")
            ax2.plot(ts[: t + 1], speed[: t + 1], "-", color="#00E5FF", lw=2.0)
            ax2.set_xlim(0, max(30.5, ts[-1] + 0.5)); ax2.set_ylim(10, 35)
            ax2.set_xlabel("时间（s）", color="white", fontsize=9.2)
            ax2.set_ylabel("车速（m/s）", color="white", fontsize=9.2)
            ax2.tick_params(colors="white", labelsize=8.5)
            ax2.grid(True, alpha=0.2, color="white")
            ax2.set_title("自车车速", color="#00E5FF", fontsize=10, fontweight="bold", loc="left")

            frames.append(_fig_to_rgb(fig))
            plt.close(fig)
    frames.extend([frames[-1]] * int(2.0 * VIDEO_FPS))
    _write_mp4(out_path, frames, fps=VIDEO_FPS)


def main(selected: set[int]):
    out_dir = os.path.join(ROOT, "videos_v2")
    os.makedirs(out_dir, exist_ok=True)
    e1 = os.path.join(ROOT, "results_v2", "E1")

    sd = SafeInteractiveDreamerV2.load(os.path.join(e1, "safe_dreamer", "seed0", "ckpt", "final.pt"), device="cpu")
    wo = SafeInteractiveDreamerV2.load(os.path.join(e1, "dreamer_wo_lag", "seed0", "ckpt", "final.pt"), device="cpu")
    rppo = RecurrentPPO.load(os.path.join(e1, "recurrent_ppo_lag", "seed0", "ckpt", "final.zip"), device="cpu")
    ppo = PPO.load(os.path.join(e1, "ppo", "seed0", "ckpt", "final.zip"), device="cpu")
    ppo_lag = PPO.load(os.path.join(e1, "ppo_lag", "seed0", "ckpt", "final.zip"), device="cpu")
    rule = IDMMOBILSameObsAgent()
    std = dict(obs_mode="persistent")
    OURS = "Safe-Interactive Dreamer（本文）"

    jobs = {
        1: lambda: render_rows(
            [(OURS, "#00BFA5", "dreamer", sd, std, None),
             ("Dreamer（无安全约束）", "#FFA726", "dreamer", wo, std, None),
             ("RecurrentPPO-Lag", "#BA68C8", "rppo", rppo, std, None)],
            "三种方法同场景对比", 1_000_010, os.path.join(out_dir, "demo_comparison_v2.mp4")),
        2: lambda: render_imagination_vs_reality(sd, 1_000_010, os.path.join(out_dir, "imagination_vs_reality_v2.mp4")),
        3: lambda: render_rows(
            [("本文方法 + TTC 护盾", "#00BFA5", "dreamer", sd, dict(aggressive_ratio=0.70, obs_mode="persistent"), RuleTTCShield()),
             ("PPO（无约束、无护盾）", "#FF5252", "ppo", ppo, dict(aggressive_ratio=0.70, obs_mode="persistent"), None)],
            "分布外测试：70% 激进车", 1_000_018, os.path.join(out_dir, "demo_ood_aggr70_shield_v2.mp4")),
        4: lambda: render_rows(
            [("本文方法（无护盾）", "#FFA726", "dreamer", sd, std, None),
             ("本文方法 + TTC 护盾", "#00BFA5", "dreamer", sd, std, RuleTTCShield())],
            "失败案例与护盾反事实", 1_000_080, os.path.join(out_dir, "demo_failure_shield_v2.mp4")),
        5: lambda: render_risk_awareness(sd, 1_000_012, os.path.join(out_dir, "demo_risk_awareness_v2.mp4"),
                                         title="世界模型的风险感知"),
        6: lambda: render_rows(
            [(OURS, "#00BFA5", "dreamer", sd, dict(obs_mode="persistent", obs_noise_std=0.06, obs_dropout_prob=0.15), None),
             ("IDM+MOBIL 规则（同观测）", "#B0BEC5", "rule", rule, dict(obs_mode="persistent", obs_noise_std=0.06, obs_dropout_prob=0.15), None)],
            "强传感器噪声（σ = 0.06，目标丢失 15%）", SEED_NOISE, os.path.join(out_dir, "demo_noise_robustness_v2.mp4")),
        7: lambda: render_rows(
            [(OURS, "#00BFA5", "dreamer", sd, std, None),
             ("PPO-Lag（无模型 + 拉格朗日约束）", "#56B4E9", "ppo", ppo_lag, std, None)],
            "有模型 vs 无模型的约束学习", SEED_PPOLAG, os.path.join(out_dir, "demo_vs_ppolag_v2.mp4")),
        8: lambda: render_rows(
            [("本文方法（无护盾）", "#FFA726", "dreamer", sd, dict(obs_mode="persistent", vehicles_count=40, vehicles_density=1.95), None),
             ("本文方法 + TTC 护盾", "#00BFA5", "dreamer", sd, dict(obs_mode="persistent", vehicles_count=40, vehicles_density=1.95), RuleTTCShield())],
            "分布外测试：高密度车流（40 辆）", SEED_DENSE, os.path.join(out_dir, "demo_dense_shield_v2.mp4")),
    }
    for k in sorted(jobs):
        if not selected or k in selected:
            print(f"[video {k}]", flush=True)
            jobs[k]()
    print("DONE", flush=True)


# Seeds picked by scanning the paired test seeds 1_000_000.. for clear, representative episodes
SEED_NOISE = 1_000_022
SEED_PPOLAG = 1_000_023
SEED_DENSE = 1_000_007

if __name__ == "__main__":
    main({int(x) for x in sys.argv[1:]})
