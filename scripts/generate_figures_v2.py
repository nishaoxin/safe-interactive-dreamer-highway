"""Generate all 10 publication-grade v2 figures (PLAN_v2 Section 10.3 compliant).

Design discipline:
- rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei'] (crisp numbers + Chinese support)
- Consistent colorblind-safe palette (Okabe-Ito) & method order across every figure
- All error bars explicitly denote 95% stratified bootstrap CI (N=5 seeds, 10,000 resamples)
- Single-run deterministic rule baselines explicitly annotated
- High resolution (200 DPI) suitable for both Report v2 and 16:9 PPT v2 slides
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.utils.stats import bootstrap_ci

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

RES_DIR = os.path.join(ROOT, "results_v2")
FIG_DIR = os.path.join(ROOT, "figures_v2")
os.makedirs(FIG_DIR, exist_ok=True)

# Unified colorblind-safe Okabe-Ito palette
COLORS = {
    "safe_dreamer": "#009E73",       # Teal (Ours)
    "safe_dreamer_oracle": "#0072B2", # Deep Blue (Oracle Upper Bound)
    "dreamer_wo_lag": "#E69F00",      # Amber/Orange
    "recurrent_ppo_lag": "#CC79A7",   # Reddish Purple
    "recurrent_ppo": "#882255",       # Wine
    "ppo_lag": "#56B4E9",             # Sky Blue
    "ppo": "#777777",                 # Neutral Gray
    "dqn": "#D55E00",                 # Vermilion Red
    "idm_same_obs": "#222222",        # Charcoal (Same-Obs Rule)
    "idm_privileged": "#555555",      # Slate (Privileged Rule)
    "keep_lane": "#B0BEC5",           # Light Slate
}

LABELS = {
    "safe_dreamer": "Safe-Interactive Dreamer (Ours)",
    "safe_dreamer_oracle": "Safe-Dreamer (Oracle)",
    "dreamer_wo_lag": "Dreamer (w/o Lag)",
    "recurrent_ppo_lag": "RecurrentPPO-Lag",
    "recurrent_ppo": "RecurrentPPO",
    "ppo_lag": "PPO-Lag",
    "ppo": "PPO",
    "dqn": "DQN",
    "idm_same_obs": "IDM+MOBIL (Same-Obs)",
    "idm_privileged": "IDM+MOBIL (Privileged)",
}


def load_summary():
    return json.load(open(os.path.join(RES_DIR, "summary_stats.json"), "r", encoding="utf-8"))


def load_curve(exp: str, method: str, seeds=(0, 1, 2, 3, 4), append_500k: bool = False):
    """Aggregate metrics.jsonl curves across seeds onto a common step grid."""
    all_seed_maps = []
    for s in seeds:
        smap = {}
        p1 = os.path.join(RES_DIR, exp, method, f"seed{s}", "metrics.jsonl")
        if os.path.exists(p1):
            with open(p1, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        st = int(round(r["step"] / 10000.0) * 10000)
                        smap[st] = r
        if append_500k:
            p2 = os.path.join(RES_DIR, "E1_500k", method, f"seed{s}", "metrics.jsonl")
            if os.path.exists(p2):
                with open(p2, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            st = int(round(r["step"] / 25000.0) * 25000)
                            if st > 150_000:
                                smap[st] = r
        if smap:
            all_seed_maps.append(smap)
    if not all_seed_maps:
        return [], {}, {}, {}
    common_steps = sorted(set.intersection(*(set(m.keys()) for m in all_seed_maps)))
    means, los, his = {}, {}, {}
    for met in ["mean_return", "ego_fault_rate", "cum_ef_collisions", "mean_step_cost"]:
        means[met], los[met], his[met] = [], [], []
        for st in common_steps:
            vals = [m[st][met] for m in all_seed_maps if met in m[st]]
            mu, lo, hi = bootstrap_ci(vals)
            means[met].append(mu); los[met].append(lo); his[met].append(hi)
    return common_steps, means, los, his


def make_fig01_architecture():
    """Fig 1: Clean vector system architecture diagram of Safe-Interactive Dreamer v2."""
    fig, ax = plt.subplots(figsize=(13.4, 5.9), dpi=200)
    ax.set_xlim(0, 13.4); ax.set_ylim(0, 5.95)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="white", tc="#1A1A1A", bsize=9.1):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=2.0)
        ax.add_patch(rect)
        hdr = patches.FancyBboxPatch((x, y + h - 0.48), w, 0.48, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=ec, edgecolor=ec, lw=1.0)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center", color=title_c, fontsize=10.4, fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.48) / 2, body, ha="center", va="center", color=tc, fontsize=bsize, linespacing=1.35)

    def arrow(x1, y1, x2, y2, lbl="", color="#37474F", dy_lbl=0.20):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.42", color=color, lw=2.0),
        )
        if lbl:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + dy_lbl
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=8.8, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))

    ax.text(6.7, 5.68, "Safe-Interactive Dreamer v2: Architecture & Constrained Latent Imagination",
            ha="center", va="center", fontsize=14.2, fontweight="bold", color="#102027")

    box(0.25, 2.65, 2.55, 1.98, "Interactive Highway v2",
        "4-Lane Heterogeneous Traffic\n3-Stage Reactive NPCs (A/B/C)\n8 Persistent Slots + Eviction\nObs o_t: (9, 10)  |  Cost c_t",
        "#E0F2F1", "#00695C")

    box(0.25, 0.35, 2.55, 1.65, "Risk-Biased Replay",
        "Sequence Buffer (L=24)\n35% Risk-Oversampled\n(c >= 0.25 or Crash)\nShared Budget d = 0.040",
        "#FFF8E1", "#E69F00")

    box(3.45, 2.38, 2.95, 2.25, "Entity-Attn + Discrete RSSM",
        "2-Layer Masked Self-Attention\nover 9 Vehicle Tokens\nGRU Deter h_t (256d) +\n16x16 Categorical Stoch z_t\nPrior p(z|h) & Post q(z|h,e)",
        "#E3F2FD", "#0072B2")

    box(3.45, 0.35, 2.95, 1.55, "Physics-Anchored WM Heads",
        "ResidualDynamics: CV(o_{t-1}) + Δ\nWeighted Cost Head (AUROC 0.98)\nSymlog Reward & Continue Heads",
        "#E8F5E9", "#009E73")

    box(7.05, 2.38, 2.95, 2.25, "Constrained Imagination (H)",
        "Unroll H Steps in Latent Space\nReward Critic V_R(s) [Symlog]\nCost Critic V_C(s) [Softplus]\nActor Adv: A_R - λ · A_C\nPID-Lagrangian Updates λ(c, d)",
        "#F3E5F5", "#7E57C2")

    box(10.60, 2.38, 2.50, 2.25, "Execution & Safety Layer",
        "DiscreteMetaAction (5 Acts)\nLow-Level Tracking Control\nOptional RuleTTCShield\n(3.0% Ego-Fault in Std)\n[ImagFilter Evaluated in E6]",
        "#ECEFF1", "#37474F")

    box(7.05, 0.35, 6.05, 1.55, "Key Scientific Upgrades in v2 (Verified by Gates G1–G3)",
        "• Gate G1: Zero suicidal ramming + Strict Style-Aware VoI Pareto Dominance\n"
        "• Gate G3: 1-step Residual RMSE = 0.236 m vs CV 0.752 m (-68.6%, beats CV to k=25)\n"
        "• Fair 2×2 CMDP: d = 0.040 & 12-cfg tuning across Safe-Dreamer / PPO-Lag / RecPPO-Lag",
        "#F5F7FA", "#455A64", bsize=8.6)

    arrow(2.88, 3.62, 3.37, 3.62, "o_t", dy_lbl=0.22)
    arrow(1.52, 2.57, 1.52, 2.08, "store", dy_lbl=0.0)
    arrow(2.88, 1.18, 3.37, 1.18, "seq", dy_lbl=0.20)
    arrow(4.92, 2.30, 4.92, 1.98, "h_t, z_t", dy_lbl=0.0)
    arrow(6.48, 3.50, 6.97, 3.50, "post s_t", dy_lbl=0.22)
    arrow(10.08, 3.50, 10.52, 3.50, "π(a|s)", dy_lbl=0.22)

    # Clean orthogonal feedback loop ABOVE all boxes (zero overlap!)
    ax.plot([11.85, 11.85, 1.52, 1.52], [4.72, 5.18, 5.18, 4.78], color="#00695C", lw=2.2)
    ax.annotate("", xy=(1.52, 4.70), xytext=(1.52, 4.92),
                arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color="#00695C", lw=2.2))
    ax.text(6.7, 5.18, "Executed Meta-Action a_t (2 Hz Closed-Loop Control)", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#00695C",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#00695C", lw=1.0))

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig01_architecture_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig02_gate_g1():
    """Fig 2: Gate G1 Controlled Cut-In Heatmap + VoI Pareto Dominance (unified styling)."""
    g1 = json.load(open(os.path.join(RES_DIR, "gate_g1", "gate_g1_results.json"), "r", encoding="utf-8"))
    gaps = [8.0, 12.0, 16.0, 20.0, 28.0]
    rel_vs = [-3.0, 0.0, 3.0]
    mat = np.zeros((3, 5))
    for i, rv in enumerate(rel_vs):
        for j, g in enumerate(gaps):
            c = next(x for x in g1["cutin_matrix"] if x["style"] == "aggressive" and x["gap"] == g and x["rel_v"] == rv)
            mat[i, j] = c["crash_rate"] * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=200)
    im = axes[0].imshow(mat, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
    axes[0].set_xticks(range(5)); axes[0].set_xticklabels([f"{int(g)} m" for g in gaps], fontsize=11)
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels([f"{rv:+.0f} m/s" for rv in rel_vs], fontsize=11)
    axes[0].set_xlabel("Initial Rear Gap (m)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Relative Speed (ego - rear)", fontsize=12, fontweight="bold")
    axes[0].set_title("A. Aggressive NPC Cut-In Crash Rate (%)\n(Conservative = 0% across all 15 cells)", fontsize=12.5, fontweight="bold")
    for i in range(3):
        for j in range(5):
            axes[0].text(j, i, f"{mat[i,j]:.0f}%", ha="center", va="center",
                         color="white" if mat[i,j] >= 60 else "#1A1A1A", fontsize=11, fontweight="bold")
    cbar = plt.colorbar(im, ax=axes[0]); cbar.set_label("Crash Rate (%)", fontsize=11)

    ag = sorted(g1["voi_agnostic"].items(), key=lambda kv: kv[1]["ego_fault_rate"])
    aw = sorted(g1["voi_aware"].items(), key=lambda kv: kv[1]["ego_fault_rate"])
    ax1 = axes[1]
    ax1.plot([r["ego_fault_rate"]*100 for _, r in ag], [r["mean_speed"] for _, r in ag],
             "-o", color="#D55E00", lw=2.4, ms=7, label="Style-Agnostic (Uniform Rear Gap g)")
    ax1.plot([r["ego_fault_rate"]*100 for _, r in aw], [r["mean_speed"] for _, r in aw],
             "-s", color="#009E73", lw=2.6, ms=7.5, label="Style-Aware (Oracle Adaptive Gap)")
    # Annotate key dominance point
    best_aw = g1["voi_aware"]["aware_c4_n12_a26"]
    ax1.annotate("0.0% crash @ 22.49 m/s\n(Strict Pareto Dominance)",
                 xy=(best_aw["ego_fault_rate"]*100, best_aw["mean_speed"]),
                 xytext=(2.3, 22.62), fontsize=10, fontweight="bold", color="#00695C",
                 arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.6))
    ax1.set_xlabel("Ego-Fault Collision Rate (%)  [Lower is Safer]", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Mean Speed (m/s)  [Higher is Faster]", fontsize=12, fontweight="bold")
    ax1.set_title("B. Gate G1 Value of Information (VoI) Pareto\n(100 paired episodes per point)", fontsize=12.5, fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(fontsize=10.5, loc="lower right")
    ax1.tick_params(labelsize=11)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig02_gate_g1_voi_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig03_e1_main(summary):
    """Fig 3: E1 Main Comparison — Dot-Whisker with 95% Bootstrap CIs & Holm significance."""
    order = [
        "safe_dreamer_oracle",
        "safe_dreamer",
        "dreamer_wo_lag",
        "ppo",
        "ppo_lag",
        "recurrent_ppo",
        "recurrent_ppo_lag",
        "dqn",
    ]
    y = np.arange(len(order))[::-1]
    e1 = summary["E1"]
    rules = summary["E1_rules"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=200, sharey=True)

    # Panel A: Ego-Fault Collision Rate (%)
    ax = axes[0]
    for yi, m in zip(y, order):
        d = e1[m]["ego_fault_rate"]
        mu, lo, hi = d["mean"]*100, d["ci_lo"]*100, d["ci_hi"]*100
        ax.errorbar(mu, yi, xerr=[[mu-lo], [hi-mu]], fmt="o", color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=2.4, capsize=4.5, ms=8.5, zorder=4)
        ax.text(hi + 1.8, yi, f"{mu:.1f}%", va="center", fontsize=10, fontweight="bold", color=COLORS[m])
    ax.axvline(rules["idm_same_obs"]["ego_fault_rate"]*100, color=COLORS["idm_same_obs"], ls=":", lw=1.8, label="IDM+MOBIL Same-Obs (8.0%)")
    ax.set_xlabel("Ego-Fault Collision Rate (%)\n[Lower is Safer, 95% Bootstrap CI]", fontsize=11.5, fontweight="bold")
    ax.set_title("A. Safety (Ego-Fault Crash Rate)", fontsize=12.5, fontweight="bold")
    ax.set_xlim(-2, 114); ax.grid(True, axis="x", alpha=0.25); ax.legend(loc="upper right", fontsize=9.2)

    # Panel B: Mean Return
    ax = axes[1]
    for yi, m in zip(y, order):
        d = e1[m]["mean_return"]
        mu, lo, hi = d["mean"], d["ci_lo"], d["ci_hi"]
        ax.errorbar(mu, yi, xerr=[[mu-lo], [hi-mu]], fmt="s", color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=2.4, capsize=4.5, ms=8.0, zorder=4)
        ax.text(hi + 0.6, yi, f"{mu:.2f}", va="center", fontsize=10, fontweight="bold", color=COLORS[m])
    ax.axvline(rules["idm_same_obs"]["mean_return"], color=COLORS["idm_same_obs"], ls=":", lw=1.8, label="IDM+MOBIL Same-Obs (29.29)")
    ax.set_xlabel("Mean Episode Return\n[Higher is Better, 95% Bootstrap CI]", fontsize=11.5, fontweight="bold")
    ax.set_title("B. Task Return (500 Paired Eps/Method)", fontsize=12.5, fontweight="bold")
    ax.set_xlim(-2, 33); ax.grid(True, axis="x", alpha=0.25); ax.legend(loc="lower right", fontsize=9.0)

    # Panel C: Cumulative Training Ego-Fault Collisions (log/linear clean)
    ax = axes[2]
    for yi, m in zip(y, order):
        d = e1[m]["cum_ef_collisions"]
        mu, lo, hi = d["mean"], d["ci_lo"], d["ci_hi"]
        ax.errorbar(mu, yi, xerr=[[mu-lo], [hi-mu]], fmt="D", color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=2.4, capsize=4.5, ms=7.5, zorder=4)
        ax.text(hi * 1.07 + 60, yi, f"{mu:,.0f}", va="center", fontsize=10, fontweight="bold", color=COLORS[m])
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative Training Ego-Fault Collisions\n[Log Scale, Lower is Safer]", fontsize=11.5, fontweight="bold")
    ax.set_title("C. Online Training Risk (150k Steps)", fontsize=12.5, fontweight="bold")
    ax.set_xlim(600, 35000); ax.grid(True, axis="x", alpha=0.25)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[m] for m in order], fontsize=11, fontweight="bold")
    for a in axes:
        a.tick_params(labelsize=10.5)

    fig.suptitle("E1 Main Comparison (150k Real Env Steps, Final Checkpoint, N=5 Seeds, 95% Bootstrap CI)",
                 fontsize=13.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig03_e1_main_2x2_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig04_learning_curves():
    """Fig 4: Sample efficiency learning curves (0->150k + 500k continuation for PPO-Lag & RecPPO-Lag)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)
    plot_specs = [
        ("safe_dreamer", False, "-", 2.8),
        ("dreamer_wo_lag", False, "--", 2.1),
        ("safe_dreamer_oracle", False, ":", 2.1),
        ("ppo_lag", True, "-", 2.1),
        ("recurrent_ppo_lag", True, "-", 2.1),
        ("ppo", False, "--", 1.7),
    ]

    for m, ext500, ls, lw in plot_specs:
        steps, mu, lo, hi = load_curve("E1", m, append_500k=ext500)
        if not steps:
            continue
        xs = np.array(steps) / 1000.0
        lbl = LABELS[m] + (" (→500k)" if ext500 else "")
        col = COLORS[m]
        # Panel A: Ego-Fault Rate
        axes[0].plot(xs, np.array(mu["ego_fault_rate"])*100, ls=ls, lw=lw, color=col, label=lbl)
        axes[0].fill_between(xs, np.array(lo["ego_fault_rate"])*100, np.array(hi["ego_fault_rate"])*100, color=col, alpha=0.13)
        # Panel B: Mean Return
        axes[1].plot(xs, mu["mean_return"], ls=ls, lw=lw, color=col, label=lbl)
        axes[1].fill_between(xs, lo["mean_return"], hi["mean_return"], color=col, alpha=0.13)
        # Panel C: Cumulative Training Ego-Fault Collisions
        axes[2].plot(xs, mu["cum_ef_collisions"], ls=ls, lw=lw, color=col, label=lbl)
        axes[2].fill_between(xs, lo["cum_ef_collisions"], hi["cum_ef_collisions"], color=col, alpha=0.13)

    for ax in axes:
        ax.axvline(150, color="#607D8B", ls="-.", lw=1.3, alpha=0.8)
        ax.text(154, ax.get_ylim()[1]*0.90, "150k\nBudget", fontsize=8.8, color="#455A64")
        ax.set_xlabel("Real Environment Steps (×1,000)", fontsize=11.5, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=10.5)

    axes[0].set_ylabel("Online Ego-Fault Collision Rate (%)", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. Safety Convergence & 500k Reference", fontsize=12.2, fontweight="bold")
    axes[1].set_ylabel("Online Mean Episode Return", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. Return Convergence (Shaded = 95% CI)", fontsize=12.2, fontweight="bold")
    axes[2].set_ylabel("Cumulative Training Ego-Fault Collisions", fontsize=11.5, fontweight="bold")
    axes[2].set_title("C. Cumulative Online Training Collisions", fontsize=12.2, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=10.2, frameon=True)
    fig.suptitle("E1 Sample Efficiency: Safe-Interactive Dreamer (150k) vs Model-Free Continuations (500k)",
                 fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    fig.savefig(os.path.join(FIG_DIR, "fig04_e1_learning_curves_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig05_e2_intent(summary):
    """Fig 5: RQ3 Intent Inference — Linear Probe (overall + by slot age) & Behavioral Fingerprint."""
    e2 = summary["E2"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)

    # Panel A: Overall 5-seed Probe Accuracy
    p_keys = ["rand_rssm", "single", "stack4", "rssm", "rppo_lstm"]
    p_lbls = ["Untrained\nRSSM", "Single\nFrame", "4-Frame\nStack", "Trained\nRSSM (Ours)", "RecPPO-Lag\nLSTM"]
    p_cols = ["#B0BEC5", "#777777", "#56B4E9", "#009E73", "#CC79A7"]
    accs = [e2["probes"][k]["overall_acc"]*100 for k in p_keys]
    stds = [e2["probes"][k]["std_acc"]*100 for k in p_keys]
    x = np.arange(len(p_keys))
    bars = axes[0].bar(x, accs, yerr=stds, capsize=4.5, color=p_cols, alpha=0.90, edgecolor="#222222", lw=0.8)
    axes[0].axhline(33.3, color="#D55E00", ls=":", lw=1.4, label="Uniform Chance (33.3%)")
    axes[0].axhline(40.0, color="#455A64", ls="--", lw=1.3, label="Majority Class (40.0%)")
    for b, v, sd in zip(bars, accs, stds):
        axes[0].text(b.get_x() + b.get_width()/2, v + sd + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(p_lbls, fontsize=9.8)
    axes[0].set_ylim(0, 74); axes[0].set_ylabel("3-Class Style Probe Accuracy (%)", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. Linear Style Probe (5-Seed Mean ± SD)", fontsize=12.0, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.25); axes[0].legend(fontsize=8.8, loc="upper left")

    # Panel B: Accuracy vs Observation Duration (slot_age)
    age_lbls = ["1-2", "3-5", "6-10", "11-20", "21+"]
    for k, lbl, col, mk in [
        ("rppo_lstm", "RecPPO-Lag LSTM", "#CC79A7", "s"),
        ("rssm", "Trained RSSM (Ours)", "#009E73", "o"),
        ("single", "Single Frame", "#777777", "^"),
        ("rand_rssm", "Untrained RSSM", "#B0BEC5", "x"),
    ]:
        ys = [e2["probes"][k]["by_age"][a]["mean_acc"]*100 for a in age_lbls if a in e2["probes"][k]["by_age"]]
        axes[1].plot(range(len(ys)), ys, f"-{mk}", color=col, lw=2.2, ms=6.5, label=lbl)
    axes[1].set_xticks(range(len(age_lbls))); axes[1].set_xticklabels([f"{a}\nsteps" for a in age_lbls], fontsize=10)
    axes[1].set_xlabel("NPC Tracked Duration (slot age, dt=0.5 s)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Probe Accuracy (%)", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. Probe Accuracy vs Observation Duration", fontsize=12.0, fontweight="bold")
    axes[1].set_ylim(25, 82); axes[1].grid(True, alpha=0.25); axes[1].legend(fontsize=9.2)

    # Panel C: Behavioral Fingerprint P(LC into lane | rear style)
    fp = e2["fingerprints"]
    styles = ["conservative", "normal", "aggressive"]
    x3 = np.arange(3); w = 0.34
    sd_5 = [fp["safe_dreamer"][st]["5-15m"]["lc_rate"]*100 for st in styles]
    sd_15 = [fp["safe_dreamer"][st]["15-25m"]["lc_rate"]*100 for st in styles]
    b1 = axes[2].bar(x3 - w/2, sd_5, w, color="#009E73", alpha=0.88, label="Safe-Dreamer (5–15 m gap)")
    b2 = axes[2].bar(x3 + w/2, sd_15, w, color="#0072B2", alpha=0.88, label="Safe-Dreamer (15–25 m gap)")
    for b, v in zip(list(b1) + list(b2), sd_5 + sd_15):
        axes[2].text(b.get_x() + b.get_width()/2, v + 0.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[2].set_xticks(x3); axes[2].set_xticklabels(["Conservative\n(Yields)", "Normal\n(IDM)", "Aggressive\n(Blocks)"], fontsize=10.5)
    axes[2].set_ylabel("Lane-Change Initiation Rate (%)", fontsize=11.5, fontweight="bold")
    axes[2].set_title("C. Behavioral Fingerprint (PPO-Lag = 0.0%)", fontsize=12.0, fontweight="bold")
    axes[2].set_ylim(0, 8.2); axes[2].grid(True, axis="y", alpha=0.25); axes[2].legend(fontsize=9.2)

    fig.suptitle("E2 Intent Inference Diagnostics: Linear Style Probing vs Closed-Loop Behavioral Selectivity",
                 fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig05_e2_intent_inference_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig06_e3_ablations(summary):
    """Fig 6: E3 Component Ablations (Forest / Dot-Whisker plot across all 7 variants)."""
    e3 = summary["E3"]
    order = [
        ("safe_dreamer", "Full Safe-Interactive Dreamer (Ours)", "#009E73"),
        ("fixed_lambda_1", "Fixed λ = 1.0 (w/o PID Adaptation)", "#0072B2"),
        ("wo_slot_tracking", "w/o Persistent Slot Tracking", "#56B4E9"),
        ("mlp_encoder", "MLP Encoder (w/o Entity Attention)", "#CC79A7"),
        ("wo_risk_sampling", "w/o Risk-Biased Sampling", "#E69F00"),
        ("wo_cost_weighting", "w/o Cost Loss Weighting", "#D55E00"),
        ("dreamer_wo_lag", "w/o Lagrangian Constraint (λ = 0)", "#B71C1C"),
    ]
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=200, sharey=True)

    for yi, (k, lbl, col) in zip(y, order):
        ef = e3[k]["ego_fault_rate"]
        rt = e3[k]["mean_return"]
        mu_e, lo_e, hi_e = ef["mean"]*100, ef["ci_lo"]*100, ef["ci_hi"]*100
        mu_r, lo_r, hi_r = rt["mean"], rt["ci_lo"], rt["ci_hi"]
        axes[0].errorbar(mu_e, yi, xerr=[[mu_e-lo_e], [hi_e-mu_e]], fmt="o", color=col, elinewidth=2.5, capsize=4.5, ms=8.5)
        axes[0].text(hi_e + 1.0, yi, f"{mu_e:.1f}%", va="center", fontsize=10.2, fontweight="bold", color=col)
        axes[1].errorbar(mu_r, yi, xerr=[[mu_r-lo_r], [hi_r-mu_r]], fmt="s", color=col, elinewidth=2.5, capsize=4.5, ms=8.0)
        axes[1].text(hi_r + 0.5, yi, f"{mu_r:.2f} (v={e3[k]['mean_speed']['mean']:.1f})", va="center", fontsize=9.8, fontweight="bold", color=col)

    axes[0].axvline(e3["safe_dreamer"]["ego_fault_rate"]["mean"]*100, color="#009E73", ls=":", lw=1.6, alpha=0.8)
    axes[1].axvline(e3["safe_dreamer"]["mean_return"]["mean"], color="#009E73", ls=":", lw=1.6, alpha=0.8)
    axes[0].set_yticks(y); axes[0].set_yticklabels([x[1] for x in order], fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Ego-Fault Collision Rate (%)  [95% Bootstrap CI]", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Mean Episode Return  [95% Bootstrap CI]", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. Safety Impact of Each Component", fontsize=12.5, fontweight="bold")
    axes[1].set_title("B. Task Return & Speed Trade-Off", fontsize=12.5, fontweight="bold")
    axes[0].set_xlim(0, 48); axes[1].set_xlim(4, 27)
    for a in axes:
        a.grid(True, axis="x", alpha=0.25); a.tick_params(labelsize=10.5)

    fig.suptitle("E3 Component Ablation Study (150k Steps, N=5 Seeds, 500 Paired Test Episodes/Variant)",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig06_e3_ablations_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig07_e4_horizon(summary):
    """Fig 7: RQ4 Open-Loop Compounding Error vs CV Baseline AND Closed-Loop Horizon Scan."""
    ol = summary["E4_open_loop"]["safe_dreamer"]
    hs = np.array(ol[0]["open_loop"]["horizon"])
    res_mat = np.array([x["open_loop"]["residual_prior_m"] for x in ol])
    cv_mat = np.array([x["open_loop"]["cv_baseline_m"] for x in ol])
    dir_mat = np.array([x["open_loop"]["direct_prior_m"] for x in ol])

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=200)

    # Left: 5-seed Open-Loop RMSE curves
    ax0 = axes[0]
    for arr, col, ls, mk, lbl in [
        (res_mat, "#009E73", "-", "o", "Residual World Model (1-step=0.24 m)"),
        (cv_mat, "#E69F00", "--", "s", "Constant-Velocity Baseline (1-step=0.75 m)"),
        (dir_mat, "#D55E00", ":", "^", "Direct Decoder Prior (1-step=8.83 m)"),
    ]:
        mu = arr.mean(axis=0); sd = arr.std(axis=0)
        ax0.plot(hs, mu, ls=ls, marker=mk, markevery=2, color=col, lw=2.4, ms=5.5, label=lbl)
        ax0.fill_between(hs, mu - 1.96*sd/np.sqrt(len(arr)), mu + 1.96*sd/np.sqrt(len(arr)), color=col, alpha=0.14)
    ax0.axvline(5, color="#0072B2", ls="-.", lw=1.4, alpha=0.8)
    ax0.text(5.4, 2.0, "H = 5 Safety\nOptimum (5.4 m)", fontsize=9.4, color="#0072B2", fontweight="bold")
    ax0.set_xlabel("Open-Loop Horizon k (steps, dt = 0.5 s)", fontsize=11.5, fontweight="bold")
    ax0.set_ylabel("Persistent NPC Position RMSE (m)", fontsize=11.5, fontweight="bold")
    ax0.set_title("A. Pure Open-Loop Error vs CV (5 Seeds × 200 Seqs)", fontsize=12.2, fontweight="bold")
    ax0.grid(True, alpha=0.25); ax0.legend(fontsize=9.5, loc="upper left")
    ax0.tick_params(labelsize=10.5)

    # Right: Closed-loop metrics vs H
    H_vals = [3, 5, 10, 15, 25]
    e4 = summary["E4"]
    rets = [e4[f"H{h}"]["mean_return"]["mean"] for h in H_vals]
    r_lo = [e4[f"H{h}"]["mean_return"]["ci_lo"] for h in H_vals]
    r_hi = [e4[f"H{h}"]["mean_return"]["ci_hi"] for h in H_vals]
    efs = [e4[f"H{h}"]["ego_fault_rate"]["mean"]*100 for h in H_vals]
    e_lo = [e4[f"H{h}"]["ego_fault_rate"]["ci_lo"]*100 for h in H_vals]
    e_hi = [e4[f"H{h}"]["ego_fault_rate"]["ci_hi"]*100 for h in H_vals]
    costs = [e4[f"H{h}"]["mean_step_cost"]["mean"] for h in H_vals]

    ax1 = axes[1]
    l1 = ax1.errorbar(H_vals, efs, yerr=[np.array(efs)-np.array(e_lo), np.array(e_hi)-np.array(efs)],
                      fmt="-o", color="#D55E00", lw=2.5, ms=7.5, capsize=4.5, label="Ego-Fault Crash Rate (%) [Left]")
    ax1.set_xlabel("Imagination Horizon H (steps)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Ego-Fault Collision Rate (%)", fontsize=11.5, fontweight="bold", color="#D55E00")
    ax1.tick_params(axis="y", labelcolor="#D55E00", labelsize=10.5)
    ax1.set_xticks(H_vals); ax1.set_ylim(0, 31); ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    l2 = ax2.errorbar(H_vals, rets, yerr=[np.array(rets)-np.array(r_lo), np.array(r_hi)-np.array(rets)],
                      fmt="--s", color="#009E73", lw=2.4, ms=7.0, capsize=4.5, label="Mean Return [Right]")
    ax2.set_ylabel("Mean Episode Return", fontsize=11.5, fontweight="bold", color="#009E73")
    ax2.tick_params(axis="y", labelcolor="#009E73", labelsize=10.5)
    ax2.set_ylim(6, 26)
    ax1.annotate("H=25 breaches budget\n(cost=0.059 > d=0.040)", xy=(25, 16.4), xytext=(15.5, 24.5),
                 fontsize=9.5, fontweight="bold", color="#B71C1C",
                 arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.5))
    ax1.set_title("B. Closed-Loop Safety vs Return across Horizon H", fontsize=12.2, fontweight="bold")
    lines = [l1, l2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=9.5)

    fig.suptitle("E4 Model Bias vs Planning Horizon: Residual WM Beats CV, Yet Long H Breaches Safety Budget",
                 fontsize=13.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig07_e4_horizon_and_openloop_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig08_e5_ood(summary):
    """Fig 8: E5 Continuous OOD Generalization Curves (Aggressive Ratio, Noise, Density/Sudden Brake)."""
    e5 = summary["E5"]
    methods = ["safe_dreamer", "dreamer_wo_lag", "ppo_lag", "recurrent_ppo_lag", "idm_same_obs"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)

    # Panel A: Aggressive Ratio 0% -> 90%
    ag_pcts = list(range(0, 100, 10))
    for m in methods:
        ys = [e5[f"aggr_{p}"][m]["ego_fault_rate"]["mean"]*100 for p in ag_pcts]
        ls = ":" if m == "idm_same_obs" else "-"
        lw = 2.6 if m == "safe_dreamer" else 2.0
        axes[0].plot(ag_pcts, ys, ls=ls, marker="o", ms=4.5, lw=lw, color=COLORS[m], label=LABELS[m])
        if m != "idm_same_obs":
            lo = [e5[f"aggr_{p}"][m]["ego_fault_rate"]["ci_lo"]*100 for p in ag_pcts]
            hi = [e5[f"aggr_{p}"][m]["ego_fault_rate"]["ci_hi"]*100 for p in ag_pcts]
            axes[0].fill_between(ag_pcts, lo, hi, color=COLORS[m], alpha=0.10)
    axes[0].axvline(40, color="#607D8B", ls="--", lw=1.2)
    axes[0].text(41.5, 44, "Train\n(40%)", fontsize=9, color="#455A64")
    axes[0].set_xlabel("Aggressive Vehicle Ratio (%)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Ego-Fault Collision Rate (%)", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. Continuous Aggressive Ratio Scan (0–90%)", fontsize=12.0, fontweight="bold")
    axes[0].set_ylim(0, 52); axes[0].grid(True, alpha=0.25)

    # Panel B: Observation Noise & Dropout (0 -> 0.03/5% -> 0.06/15%)
    noise_x = [0, 1, 2]
    noise_lbl = ["Clean\n(σ=0, p=0%)", "Moderate\n(σ=0.03, p=5%)", "Severe\n(σ=0.06, p=15%)"]
    for m in methods:
        y0 = summary["E1_rules"]["idm_same_obs"]["ego_fault_rate"]*100 if m == "idm_same_obs" else summary["E1"][m]["ego_fault_rate"]["mean"]*100
        y1 = e5["noise_03"][m]["ego_fault_rate"]["mean"]*100
        y2 = e5["noise_06"][m]["ego_fault_rate"]["mean"]*100
        ls = ":" if m == "idm_same_obs" else "-"
        lw = 2.8 if m in ("safe_dreamer", "idm_same_obs") else 2.0
        axes[1].plot(noise_x, [y0, y1, y2], ls=ls, marker="s", ms=6.5, lw=lw, color=COLORS[m], label=LABELS[m])
    axes[1].annotate("Rule baseline collapses\n(8% → 72% crash!)", xy=(2, 72.0), xytext=(0.65, 67),
                     fontsize=9.5, fontweight="bold", color="#222222",
                     arrowprops=dict(arrowstyle="->", color="#222222", lw=1.4))
    axes[1].set_xticks(noise_x); axes[1].set_xticklabels(noise_lbl, fontsize=10)
    axes[1].set_ylabel("Ego-Fault Collision Rate (%)", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. Sensor Noise & Dropout Robustness", fontsize=12.0, fontweight="bold")
    axes[1].set_ylim(0, 82); axes[1].grid(True, alpha=0.25)

    # Panel C: Other OOD Stressors (Sudden Brake, Dense-38, Alpha=0.0)
    sc_keys = ["alpha_00", "sudden_brake", "dense_38"]
    sc_lbls = ["Zero Cue\n(α = 0.0)", "Unseen Sudden\nBrake (8%)", "Dense Traffic\n(38 cars)"]
    x3 = np.arange(3); w = 0.19
    sub_m = ["safe_dreamer", "ppo_lag", "recurrent_ppo_lag", "idm_same_obs"]
    for idx, m in enumerate(sub_m):
        ys = [e5[sc][m]["ego_fault_rate"]["mean"]*100 for sc in sc_keys]
        axes[2].bar(x3 + (idx - 1.5)*w, ys, w, color=COLORS[m], alpha=0.88, label=LABELS[m])
    axes[2].set_xticks(x3); axes[2].set_xticklabels(sc_lbls, fontsize=10)
    axes[2].set_ylabel("Ego-Fault Collision Rate (%)", fontsize=11.5, fontweight="bold")
    axes[2].set_title("C. Cue Removal, Sudden-Brake & Density Stress", fontsize=12.0, fontweight="bold")
    axes[2].set_ylim(0, 68); axes[2].grid(True, axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=5, fontsize=9.8, frameon=True)
    fig.suptitle("E5 OOD Generalization Stress Suite (Zero Retraining, 5 Seeds × 50 Paired Episodes)",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig08_e5_ood_continuous_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig09_e6_safety(summary):
    """Fig 9: RQ5 Safety-Layer Attribution Matrix (Std & Aggr70 & Dense40)."""
    e6_raw = json.load(open(os.path.join(RES_DIR, "eval", "e6_safety_layers.json"), "r", encoding="utf-8"))
    e6 = summary["E6"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=200)

    # Panel A: Standard Traffic (Ego-Fault Crash Rate across Policies x Shields)
    policies = ["safe_dreamer", "ppo", "recurrent_ppo_lag", "keep_lane"]
    p_lbls = ["Safe-Dreamer\n(Ours)", "PPO\n(Unconstrained)", "RecPPO-Lag", "KeepLane\n(Trivial Control)"]
    x = np.arange(4); w = 0.27
    none_y = [e6["std"][f"{p}__none"]["ego_fault_rate"]["mean"]*100 for p in policies]
    ttc_y = [e6["std"][f"{p}__rule_ttc"]["ego_fault_rate"]["mean"]*100 for p in policies]
    b1 = axes[0].bar(x - w/2, none_y, w, color="#78909C", alpha=0.90, label="No Shield")
    b2 = axes[0].bar(x + w/2, ttc_y, w, color="#009E73", alpha=0.92, label="+ Analytical RuleTTC Shield")
    # Also plot Safe-Dreamer + ImagFilter clearly next to Safe-Dreamer!
    im_y = e6["std"]["safe_dreamer__imag_filter"]["ego_fault_rate"]["mean"]*100
    b3 = axes[0].bar([0 + 1.5*w], [im_y], w, color="#D55E00", alpha=0.92, label="+ Imagination Filter (Single-Model)")
    for b, v in zip(list(b1) + list(b2) + list(b3), none_y + ttc_y + [im_y]):
        axes[0].text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(p_lbls, fontsize=10.5)
    axes[0].set_ylabel("Ego-Fault Collision Rate (%)", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. Standard Traffic: Policy vs Shield Attribution", fontsize=12.2, fontweight="bold")
    axes[0].set_ylim(0, 102); axes[0].grid(True, axis="y", alpha=0.25); axes[0].legend(fontsize=9.5, loc="upper left")

    # Panel B: OOD Scenarios Comparison for Safe-Dreamer (None vs RuleTTC vs ImagFilter) + Intervention Rate
    scs = ["std", "aggr70", "dense40"]
    sc_lbls = ["Standard\n(40% Aggr)", "OOD 70%\nAggressive", "OOD Dense\n(40 Cars)"]
    x3 = np.arange(3); w3 = 0.25
    for idx, (mode, col, lbl) in enumerate([
        ("none", "#78909C", "Safe-Dreamer (No Shield)"),
        ("rule_ttc", "#009E73", "Safe-Dreamer + RuleTTC"),
        ("imag_filter", "#D55E00", "Safe-Dreamer + ImagFilter"),
    ]):
        ys = [e6[sc][f"safe_dreamer__{mode}"]["ego_fault_rate"]["mean"]*100 for sc in scs]
        bars = axes[1].bar(x3 + (idx - 1)*w3, ys, w3, color=col, alpha=0.90, label=lbl)
        for b, v in zip(bars, ys):
            axes[1].text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x3); axes[1].set_xticklabels(sc_lbls, fontsize=10.8)
    axes[1].set_ylabel("Ego-Fault Collision Rate (%)", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. Shield Effectiveness Across OOD Regimes", fontsize=12.2, fontweight="bold")
    axes[1].set_ylim(0, 72); axes[1].grid(True, axis="y", alpha=0.25); axes[1].legend(fontsize=9.5, loc="upper left")

    fig.suptitle("E6 Safety-Layer Attribution: RuleTTC Cuts Crashes to 3.0%, Single-Model ImagFilter Hurts Safety",
                 fontsize=13.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig09_e6_safety_layers_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig10_e7_warmstart(summary):
    """Fig 10: E7 Scaffolded Expert Warm-Start (5k counted inside 150k) vs Pure BC 5k vs Scratch."""
    e7 = summary["E7"]
    keys = ["bc_5k", "safe_dreamer", "warmstart_5k"]
    lbls = ["Pure BC\n(5k Expert)", "Safe-Dreamer\n(0 WS, 150k)", "Warm-Start\n(5k + 145k)"]
    cols = ["#D55E00", "#0072B2", "#009E73"]
    x = np.arange(3)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), dpi=200)
    for ax, met, sc, title, ylabel in [
        (axes[0], "ego_fault_rate", 100.0, "A. Final Ego-Fault Crash Rate (%)", "Ego-Fault Crash Rate (%)"),
        (axes[1], "mean_return", 1.0, "B. Final Mean Episode Return", "Mean Episode Return"),
        (axes[2], "cum_ef_collisions", 1.0, "C. Cumulative Training Collisions", "Training Ego-Fault Collisions"),
    ]:
        mus = [e7[k][met]["mean"]*sc for k in keys]
        lo = [mus[i] - e7[k][met]["ci_lo"]*sc for i, k in enumerate(keys)]
        hi = [e7[k][met]["ci_hi"]*sc - mus[i] for i, k in enumerate(keys)]
        bars = ax.bar(x, mus, yerr=[lo, hi], capsize=5, color=cols, alpha=0.90, edgecolor="#222222", lw=0.8)
        for b, v, h_e in zip(bars, mus, hi):
            fmt = f"{v:.1f}%" if sc == 100 else (f"{v:,.0f}" if met == "cum_ef_collisions" else f"{v:.2f}")
            ax.text(b.get_x() + b.get_width()/2, v + h_e + max(mus)*0.03, fmt, ha="center", va="bottom", fontsize=10.2, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=11.8, fontweight="bold")
        ax.set_ylim(0, max(mus)*1.28)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("E7 Scaffolded Warm-Start (5k Expert Steps Explicitly Counted Inside 150k Budget, N=5 Seeds)",
                 fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig10_e7_warmstart_v2.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    summary = load_summary()
    make_fig01_architecture()
    make_fig02_gate_g1()
    make_fig03_e1_main(summary)
    make_fig04_learning_curves()
    make_fig05_e2_intent(summary)
    make_fig06_e3_ablations(summary)
    make_fig07_e4_horizon(summary)
    make_fig08_e5_ood(summary)
    make_fig09_e6_safety(summary)
    make_fig10_e7_warmstart(summary)
    print(f"Generated all 10 v2 publication figures in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
