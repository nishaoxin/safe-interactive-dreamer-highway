"""Render crisp, high-contrast v2 demonstration MP4 videos (100% pure Matplotlib BEV renderer — zero black pygame frames!).

Generates 3 PowerPoint-compatible H.264/yuv420p MP4 videos inside `videos_v2/`:
1. `demo_comparison_v2.mp4`:
   3-row synchronized comparison on paired test seed 1000010:
     Row 1: Safe-Interactive Dreamer (Ours)
     Row 2: Dreamer (w/o Lag)
     Row 3: RecurrentPPO-Lag (150k)
2. `imagination_vs_reality_v2.mp4`:
   15-step pure open-loop Physics-Anchored Residual World Model rollout vs Constant Velocity vs Ground Truth
   + real-time Safety Cost curve.
3. `demo_ood_aggr70_shield_v2.mp4`:
   OOD 70% Aggressive Traffic comparing Safe-Interactive Dreamer + RuleTTCShield vs Unconstrained PPO.

Frame rate: every 10 Hz highway-env physics sub-step is rendered (5 frames per 0.5 s decision step).
Videos 1 and 3 play at 20 fps (2x real time); video 2 plays at 10 fps (real time), its imagined/CV
positions are linearly interpolated between the 0.5 s keyframes at which the world model predicts.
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
from src.env.rule_agents import RuleTTCShield
from src.world_model.safe_dreamer import SafeInteractiveDreamerV2

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ACTION_NAMES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
STYLE_COLORS = {"conservative": "#43A047", "normal": "#1E88E5", "aggressive": "#E53935"}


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
            cars.append(
                {
                    "dx": dx,
                    "y": float(v.position[1]),
                    "speed": float(v.speed),
                    "style": getattr(v, "driving_style", "normal"),
                    "react": int(getattr(v, "reacting_state", 0)),
                    "crashed": bool(v.crashed),
                }
            )
    return {
        "ego_x": ex,
        "ego_y": ey,
        "ego_v": float(ego.speed),
        "ego_crashed": bool(ego.crashed),
        "cars": cars,
    }


def _draw_highway_panel(ax, snap: dict, title: str, border_col: str, title_col: str):
    ax.set_facecolor("#262D35")
    # Road asphalt spanning 4 lanes (y = 0, 4, 8, 12 -> edges -2 to +14)
    ax.add_patch(patches.Rectangle((-55, -2.0), 150, 16.0, facecolor="#2F3740", edgecolor="none", zorder=0))
    # Road shoulders (solid amber)
    ax.axhline(-2.0, color="#FFCA28", lw=2.0, zorder=1)
    ax.axhline(14.0, color="#FFCA28", lw=2.0, zorder=1)
    # Lane dividers (dashed white, scrolling with ego_x!)
    shift = -(snap["ego_x"] % 12.0)
    for ly in [2.0, 6.0, 10.0]:
        for x0 in np.arange(-60 + shift, 100, 12.0):
            ax.plot([x0, x0 + 5.5], [ly, ly], color="#CFD8DC", lw=1.2, alpha=0.65, zorder=1)

    # Draw NPC vehicles
    for c in snap["cars"]:
        fc = STYLE_COLORS.get(c["style"], "#1E88E5")
        ec = "#FFEA00" if c["react"] == 1 else ("#B9F6CA" if c["react"] == -1 else "white")
        lw = 2.2 if c["react"] != 0 else 1.0
        ax.add_patch(patches.Rectangle((c["dx"] - 2.5, c["y"] - 1.0), 5.0, 2.0, facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
        if c["react"] == 1:
            ax.text(c["dx"], c["y"] + 1.5, "BLOCK", color="#FFEA00", fontsize=7.0, fontweight="bold", ha="center", va="bottom", zorder=5)
        elif c["react"] == -1:
            ax.text(c["dx"], c["y"] + 1.5, "YIELD", color="#B9F6CA", fontsize=7.0, fontweight="bold", ha="center", va="bottom", zorder=5)

    # Draw Ego vehicle (bright cyan, glowing outline)
    ey = snap["ego_y"]
    ec_ego = "#FF1744" if snap["ego_crashed"] else "white"
    ax.add_patch(patches.Rectangle((-2.5, ey - 1.05), 5.0, 2.1, facecolor="#00E5FF", edgecolor=ec_ego, lw=2.2, zorder=4))
    ax.text(0.0, ey, "EGO", color="#0B192C", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=5)
    if snap["ego_crashed"]:
        ax.scatter([0.0], [ey], marker="*", s=380, color="#FF1744", edgecolors="#FFEA00", linewidths=1.2, zorder=6)

    ax.set_xlim(-52, 92)
    ax.set_ylim(-3.2, 15.2)
    ax.invert_yaxis()  # Lane 0 at top, Lane 3 at bottom (matches highway-env convention)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(2.5)
    ax.set_title(title, color=title_col, fontsize=9.8, fontweight="bold", loc="left", pad=4)


SUBSTEPS = 5          # 10 Hz physics / 2 Hz policy -> 5 simulator frames per decision step
PLAYBACK = 2.0        # playback speed factor shown in the video titles
VIDEO_FPS = int(round(SUBSTEPS / 0.5 * PLAYBACK))  # = 20 fps (2x real time)


def _rollout_snaps(kind: str, model, seed: int, env_kwargs: dict, rule_shield=None):
    """Roll out one paired test episode.

    Besides the per-decision snapshot, every intermediate highway-env physics frame (10 Hz) is captured by
    hooking `_automatic_rendering`, which `AbstractEnv._simulate` calls between sub-steps. The hook only
    records positions; it does not touch dynamics or RNG, so trajectories are identical to evaluation.
    Returns `subs[t]` = list of SUBSTEPS snapshots covering decision step t (last one == snaps[t]).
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

    while not done:
        if kind == "dreamer":
            act, st, a_info = model.act(obs, st, pa, f0, deterministic=True)
            pred_c = float(a_info.get("pred_cost", 0.0))
        elif kind == "rppo":
            act, lstm_states = model.predict(obs, state=lstm_states, episode_start=ep_start, deterministic=True)
            ep_start = np.zeros((1,), dtype=bool)
            act = int(np.asarray(act).item())
            pred_c = 0.0
        else:
            act, _ = model.predict(obs, deterministic=True)
            act = int(np.asarray(act).item())
            pred_c = 0.0

        inter = False
        if rule_shield is not None:
            act, inter = rule_shield.filter_action(obs, act)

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
        if len(step_subs) < SUBSTEPS:  # e.g. episode ended inside the step: pad with the final frame
            step_subs += [snaps[-1]] * (SUBSTEPS - len(step_subs))
        subs.append(step_subs[-SUBSTEPS:])
        meta.append(
            {
                "t": float(env.unwrapped.time),
                "act": ACTION_NAMES.get(act, str(act)),
                "speed": float(info["speed"]),
                "cost": float(info["safety_cost"]),
                "pred_cost": pred_c,
                "ret": ep_r,
                "crashed": bool(info["crashed"]),
                "reason": str(info.get("crash_reason", "")),
                "inter": bool(inter),
                "lc": ep_lc,
            }
        )
        done = bool(term or trunc)
    env.close()
    # Drop initial snap[0] to align 1:1 with meta steps
    return snaps[1:], meta, obs_list, act_list, first_list, cost_list, crashed, subs


def _write_mp4(path: str, frames: list[np.ndarray], fps: int = 4) -> None:
    fixed = []
    for fr in frames:
        h, w = fr.shape[:2]
        fixed.append(fr[: h - (h % 2), : w - (w % 2)])
    imageio.mimsave(path, fixed, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1)
    print(f"Saved crisp video: {path} ({len(fixed)} frames, {fixed[0].shape[1]}x{fixed[0].shape[0]})", flush=True)


def render_three_way_comparison(sd_agent, wo_agent, rppo_model, seed: int, out_path: str):
    env_kw = dict(obs_mode="persistent")
    s_sd, m_sd, obs_sd, act_sd, fst_sd, cst_sd, _, sub_sd = _rollout_snaps("dreamer", sd_agent, seed, env_kw)
    s_wo, m_wo, *_, sub_wo = _rollout_snaps("dreamer", wo_agent, seed, env_kw)
    s_rp, m_rp, *_, sub_rp = _rollout_snaps("rppo", rppo_model, seed, env_kw)

    T = max(len(s_sd), len(s_wo), len(s_rp))
    out_frames = []
    rows = [
        ("Safe-Interactive Dreamer (Ours)", "#00BFA5", sub_sd, m_sd),
        ("Dreamer (w/o Lag)", "#FFA726", sub_wo, m_wo),
        ("RecurrentPPO-Lag (150k)", "#BA68C8", sub_rp, m_rp),
    ]

    for t in range(T):
        for j in range(SUBSTEPS):
            fig, axes = plt.subplots(3, 1, figsize=(11.2, 6.6), dpi=110)
            fig.patch.set_facecolor("#11161C")
            fig.suptitle(
                f"Paired Test Episode (Seed {seed})  |  Step {t+1}/{T} (t = {t*0.5 + (j+1)*0.1:.1f} s, {PLAYBACK:.0f}x speed)  |  "
                "Cyan=Ego, Red=Aggr, Blue=Normal, Green=Cons",
                color="white", fontsize=10.8, fontweight="bold", y=0.985,
            )
            for ax, (name, col, subs, mts) in zip(axes, rows):
                idx = min(t, len(subs) - 1)
                jj = j if t < len(subs) else SUBSTEPS - 1  # finished episodes freeze on their last frame
                mt = mts[idx]
                status = f"CRASHED ({mt['reason']})" if mt["crashed"] else "SAFE"
                t_str = (
                    f"{name:<32} | Act: {mt['act']:<10} v={mt['speed']:4.1f} m/s  "
                    f"Cost={mt['cost']:.2f}  Ret={mt['ret']:5.1f}  LC={mt['lc']}  [{status}]"
                )
                _draw_highway_panel(
                    ax, subs[idx][jj], t_str,
                    border_col="#FF5252" if mt["crashed"] else col,
                    title_col="#FF8A80" if mt["crashed"] else "#E0F2F1",
                )
            fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.03, hspace=0.30)
            out_frames.append(_fig_to_rgb(fig))
            plt.close(fig)

    out_frames.extend([out_frames[-1]] * int(1.5 * VIDEO_FPS))
    _write_mp4(out_path, out_frames, fps=VIDEO_FPS)
    return s_sd, obs_sd, act_sd, fst_sd, cst_sd, sub_sd


@torch.no_grad()
def render_imagination_vs_reality(sd_agent, snaps_sd, obs_list, act_list, first_list, cost_list, out_path: str, subs_sd=None):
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

    # Keyframe k-1 for k = 0 is the last context observation (all three tracks start from the same truth)
    prev_true = np.concatenate([obs_w[ctx - 1 : ctx], true_fut], 0)
    prev_res = np.concatenate([obs_w[ctx - 1 : ctx], pred_res], 0)
    prev_cv = np.concatenate([obs_w[ctx - 1 : ctx], pred_cv], 0)

    def _xy(arr, k_, s_, a_):
        """Linear interpolation of a slot's (dx, dy) between keyframes k_-1 and k_ (metres)."""
        p0, p1 = arr[k_, s_], arr[k_ + 1, s_]
        if p0[0] < 0.5:  # slot was empty at the previous keyframe -> no interpolation
            p0 = p1
        return ((1 - a_) * p0[1] + a_ * p1[1]) * 100.0, ((1 - a_) * p0[2] + a_ * p1[2]) * 16.0

    frames = []
    for k, j in [(k_, j_) for k_ in range(H) for j_ in range(SUBSTEPS)]:
        alpha = (j + 1) / SUBSTEPS
        fig = plt.figure(figsize=(11.4, 6.6), dpi=110)
        fig.patch.set_facecolor("#11161C")
        gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.45, 0.95], hspace=0.40, left=0.07, right=0.97, top=0.93, bottom=0.08)

        # Panel 1: Crisp Reality Highway View (true 10 Hz simulator frames)
        ax0 = fig.add_subplot(gs[0])
        snap_idx = max(0, min(start + ctx + k - 1, len(snaps_sd) - 1))
        reality = subs_sd[snap_idx][j] if subs_sd is not None else snaps_sd[snap_idx]
        _draw_highway_panel(
            ax0, reality,
            f"REALITY (True 4-Lane Highway)  |  Open-Loop Step k = {k+1}/{H} (t = +{(k+1)*0.5:.1f} s, ZERO teacher forcing)",
            border_col="#00BFA5", title_col="#E0F2F1",
        )

        # Panel 2: Ego-centric BEV Imagination vs Reality vs CV
        ax1 = fig.add_subplot(gs[1])
        ax1.set_facecolor("#1B222A")
        for ly in [-6, -2, 2, 6]:
            ax1.axhline(ly, color="#556270", ls="--", lw=0.8, alpha=0.6)
        ax1.add_patch(patches.Rectangle((-2.5, -1.0), 5.0, 2.0, facecolor="#00E5FF", edgecolor="white", lw=1.4, label="Ego"))

        errs_res, errs_cv = [], []
        first_npc = True
        for s_i in range(1, 9):
            if true_fut[k, s_i, 0] > 0.5:
                # Errors are always measured at the keyframe (end of the 0.5 s step)
                ktx, kty = true_fut[k, s_i, 1] * 100.0, true_fut[k, s_i, 2] * 16.0
                krx, kry = pred_res[k, s_i, 1] * 100.0, pred_res[k, s_i, 2] * 16.0
                kcx, kcy = pred_cv[k, s_i, 1] * 100.0, pred_cv[k, s_i, 2] * 16.0
                tx, ty = _xy(prev_true, k, s_i, alpha)
                rx, ry = _xy(prev_res, k, s_i, alpha)
                cx, cy = _xy(prev_cv, k, s_i, alpha)
                if -45 <= ktx <= 85:
                    ax1.add_patch(patches.Rectangle((tx - 2.5, ty - 1.0), 5.0, 2.0, facecolor="#4CAF50", alpha=0.85, edgecolor="white", lw=1.0, label="Ground Truth NPC" if first_npc else None))
                    ax1.add_patch(patches.Rectangle((rx - 2.5, ry - 1.0), 5.0, 2.0, facecolor="none", edgecolor="#FFCA28", lw=2.2, label="Residual WM (Imagined)" if first_npc else None))
                    ax1.scatter([cx], [cy], marker="x", color="#FF7043", s=60, linewidths=2.0, label="Constant-Velocity (CV)" if first_npc else None)
                    first_npc = False
                    errs_res.append(np.hypot(krx - ktx, kry - kty))
                    errs_cv.append(np.hypot(kcx - ktx, kcy - kty))

        ax1.set_xlim(-45, 85); ax1.set_ylim(-10, 10)
        ax1.set_xlabel("Longitudinal dx relative to Ego (m)", color="white", fontsize=9.2)
        ax1.set_ylabel("Lateral dy (m)", color="white", fontsize=9.2)
        ax1.tick_params(colors="white", labelsize=8.5)
        er_m = float(np.mean(errs_res)) if errs_res else 0.0
        ec_m = float(np.mean(errs_cv)) if errs_cv else 0.0
        ax1.set_title(
            f"IMAGINATION vs REALITY (Ego-Centric BEV)  |  Mean Pos Error: Residual WM = {er_m:.2f} m  vs  CV = {ec_m:.2f} m",
            color="#FFCA28", fontsize=10.0, fontweight="bold", loc="left",
        )
        ax1.legend(loc="upper right", fontsize=8.4, facecolor="#263238", labelcolor="white", ncol=4)

        # Panel 3: Imagined vs True Safety Cost
        ax2 = fig.add_subplot(gs[2])
        ax2.set_facecolor("#1B222A")
        ks = np.arange(1, H + 1)
        ax2.plot(ks, true_cost, "-o", color="#4CAF50", lw=2.0, ms=4.5, label="True Safety Cost")
        ax2.plot(ks[: k + 1], pred_cost[: k + 1], "-s", color="#FFCA28", lw=2.2, ms=4.5, label="Imagined Cost (Open-Loop)")
        ax2.axvline(k + 1, color="#00E5FF", ls=":", lw=1.5)
        ax2.set_xlim(1, H); ax2.set_ylim(-0.05, max(0.5, float(max(true_cost.max(), pred_cost.max())) + 0.12))
        ax2.set_xlabel("Open-Loop Imagination Step k (dt = 0.5 s)", color="white", fontsize=9.2)
        ax2.set_ylabel("Safety Cost", color="white", fontsize=9.2)
        ax2.tick_params(colors="white", labelsize=8.5)
        ax2.grid(True, alpha=0.22, color="white")
        ax2.legend(loc="upper right", fontsize=8.5, facecolor="#263238", labelcolor="white")

        frames.append(_fig_to_rgb(fig))
        plt.close(fig)

    # Real-time playback (1x): 5 frames per 0.5 s step at 10 fps; keyframe positions/errors are unchanged
    fps_rt = int(round(SUBSTEPS / 0.5))
    frames.extend([frames[-1]] * (3 * fps_rt))
    _write_mp4(out_path, frames, fps=fps_rt)


def render_ood_shield_demo(sd_agent, ppo_model, seed: int, out_path: str):
    env_kw = dict(aggressive_ratio=0.70, obs_mode="persistent")
    shield = RuleTTCShield()
    s_sd, m_sd, *_, sub_sd = _rollout_snaps("dreamer", sd_agent, seed, env_kw, rule_shield=shield)
    s_pp, m_pp, *_, sub_pp = _rollout_snaps("ppo", ppo_model, seed, env_kw, rule_shield=None)

    T = max(len(s_sd), len(s_pp))
    out_frames = []
    for t in range(T):
        for j in range(SUBSTEPS):
            fig, axes = plt.subplots(2, 1, figsize=(11.2, 4.9), dpi=110)
            fig.patch.set_facecolor("#11161C")
            fig.suptitle(
                f"OOD Stress Test: 70% Aggressive Traffic (Seed {seed})  |  Step {t+1}/{T} (t = {t*0.5 + (j+1)*0.1:.1f} s, {PLAYBACK:.0f}x speed)",
                color="white", fontsize=10.8, fontweight="bold", y=0.98,
            )
            for ax, (name, col, subs, mts) in zip(
                axes,
                [
                    ("Safe-Interactive Dreamer + RuleTTC Shield", "#00BFA5", sub_sd, m_sd),
                    ("Unconstrained PPO (No Shield)", "#FF5252", sub_pp, m_pp),
                ],
            ):
                idx = min(t, len(subs) - 1)
                jj = j if t < len(subs) else SUBSTEPS - 1
                mt = mts[idx]
                tag = "SHIELD INTERVENED" if mt["inter"] else ("CRASHED" if mt["crashed"] else "SAFE")
                t_str = f"{name:<42} | Act: {mt['act']:<10} v={mt['speed']:4.1f} m/s  Cost={mt['cost']:.2f}  Ret={mt['ret']:5.1f}  [{tag}]"
                _draw_highway_panel(
                    ax, subs[idx][jj], t_str,
                    border_col="#FF5252" if mt["crashed"] else ("#FFCA28" if mt["inter"] else col),
                    title_col="#FF8A80" if mt["crashed"] else ("#FFCA28" if mt["inter"] else "#E0F2F1"),
                )
            fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.04, hspace=0.32)
            out_frames.append(_fig_to_rgb(fig))
            plt.close(fig)
    out_frames.extend([out_frames[-1]] * int(1.5 * VIDEO_FPS))
    _write_mp4(out_path, out_frames, fps=VIDEO_FPS)


def main():
    out_dir = os.path.join(ROOT, "videos_v2")
    os.makedirs(out_dir, exist_ok=True)
    e1 = os.path.join(ROOT, "results_v2", "E1")

    sd_agent = SafeInteractiveDreamerV2.load(os.path.join(e1, "safe_dreamer", "seed0", "ckpt", "final.pt"), device="cpu")
    wo_agent = SafeInteractiveDreamerV2.load(os.path.join(e1, "dreamer_wo_lag", "seed0", "ckpt", "final.pt"), device="cpu")
    rppo_model = RecurrentPPO.load(os.path.join(e1, "recurrent_ppo_lag", "seed0", "ckpt", "final.zip"), device="cpu")
    ppo_model = PPO.load(os.path.join(e1, "ppo", "seed0", "ckpt", "final.zip"), device="cpu")

    snaps_sd, obs_sd, act_sd, fst_sd, cst_sd, subs_sd = render_three_way_comparison(
        sd_agent, wo_agent, rppo_model, seed=1_000_010, out_path=os.path.join(out_dir, "demo_comparison_v2.mp4")
    )
    render_imagination_vs_reality(
        sd_agent, snaps_sd, obs_sd, act_sd, fst_sd, cst_sd,
        out_path=os.path.join(out_dir, "imagination_vs_reality_v2.mp4"), subs_sd=subs_sd,
    )
    render_ood_shield_demo(
        sd_agent, ppo_model, seed=1_000_018, out_path=os.path.join(out_dir, "demo_ood_aggr70_shield_v2.mp4")
    )
    print("ALL 3 CRISP v2 VIDEOS GENERATED!", flush=True)


if __name__ == "__main__":
    main()
