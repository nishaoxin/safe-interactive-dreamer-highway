"""Generate the v2 report/PPT figures (Chinese labels).

- Font: Microsoft YaHei (Chinese + digits), DejaVu Sans fallback; subscripts via matplotlib mathtext
- Consistent colorblind-safe palette (Okabe-Ito) & method order across every figure
- Error bars / shaded bands are 95% stratified bootstrap CI over 5 seeds
- 200 DPI, used by both the report and the PPT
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans", "SimHei"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

RES_DIR = os.path.join(ROOT, "results_v2")
FIG_DIR = os.path.join(ROOT, "figures_v2")
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = {
    "safe_dreamer": "#009E73",
    "safe_dreamer_oracle": "#0072B2",
    "dreamer_wo_lag": "#E69F00",
    "recurrent_ppo_lag": "#CC79A7",
    "recurrent_ppo": "#882255",
    "ppo_lag": "#56B4E9",
    "ppo": "#777777",
    "dqn": "#D55E00",
    "idm_same_obs": "#222222",
    "idm_privileged": "#555555",
    "keep_lane": "#B0BEC5",
}

LABELS = {
    "safe_dreamer": "Safe-Interactive Dreamer（本文）",
    "safe_dreamer_oracle": "Safe-Dreamer（Oracle 上界）",
    "dreamer_wo_lag": "Dreamer（无安全约束）",
    "recurrent_ppo_lag": "RecurrentPPO-Lag",
    "recurrent_ppo": "RecurrentPPO",
    "ppo_lag": "PPO-Lag",
    "ppo": "PPO",
    "dqn": "DQN",
    "idm_same_obs": "IDM+MOBIL 规则（同观测）",
    "idm_privileged": "IDM+MOBIL 规则（特权）",
}

CI_NOTE = "误差线为 5 种子 95% 置信区间"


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
    """Fig 1: system architecture (Chinese flowchart)."""
    fig, ax = plt.subplots(figsize=(13.4, 6.0), dpi=200)
    ax.set_xlim(0, 13.4); ax.set_ylim(0, 6.05)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="white", tc="#1A1A1A", bsize=9.6, align="center"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=2.0)
        ax.add_patch(rect)
        hdr = patches.FancyBboxPatch((x, y + h - 0.50), w, 0.50, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=ec, edgecolor=ec, lw=1.0)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", color=title_c, fontsize=11.2, fontweight="bold")
        if align == "left":
            ax.text(x + 0.18, y + (h - 0.50) / 2, body, ha="left", va="center", color=tc, fontsize=bsize, linespacing=1.55)
        else:
            ax.text(x + w / 2, y + (h - 0.50) / 2, body, ha="center", va="center", color=tc, fontsize=bsize, linespacing=1.5)

    def arrow(x1, y1, x2, y2, lbl="", color="#37474F", dy_lbl=0.20):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.42", color=color, lw=2.0))
        if lbl:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + dy_lbl
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=9.6, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))

    ax.text(6.7, 5.80, "Safe-Interactive Dreamer 总体框架：先学“世界模型”，再在想象中安全地试错",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#102027")

    box(0.25, 2.65, 2.55, 2.0, "交互式高速公路环境",
        "4 车道异质车流\n他车会让行 / 阻挡 / 急刹\n8 个持久跟踪槽位\n观测 $o_t$（9×10）+ 代价 $c_t$",
        "#E0F2F1", "#00695C")
    box(0.25, 0.35, 2.55, 1.65, "风险偏置经验回放",
        "按长度 24 的序列存储\n35% 优先采样危险片段\n（代价 ≥ 0.25 或碰撞）",
        "#FFF8E1", "#E69F00")
    box(3.45, 2.38, 2.95, 2.27, "实体注意力 + 离散 RSSM",
        "对 9 个车辆令牌做自注意力\n确定性记忆 $h_t$（GRU）\n随机隐变量 $z_t$（16×16 类别）\n先验 $p(z|h)$ / 后验 $q(z|h,e)$",
        "#E3F2FD", "#0072B2")
    box(3.45, 0.35, 2.95, 1.55, "物理锚定的预测头",
        "下一帧 = 恒速外推 + 学到的修正\n代价头：预测危险程度\n奖励头 · 回合继续头",
        "#E8F5E9", "#009E73")
    box(7.05, 2.38, 2.95, 2.27, "约束想象中的策略学习",
        "在潜空间向前想象 H 步\n奖励价值 $V_R$ · 代价价值 $V_C$\n策略优势 $A_R - \\lambda A_C$\nPID 控制器自动调节 $\\lambda$",
        "#F3E5F5", "#7E57C2")
    box(10.60, 2.38, 2.50, 2.27, "执行与安全层",
        "5 个离散元动作\n底层控制器跟踪执行\n可选 TTC 规则护盾\n（碰撞率 14.0% → 3.0%）",
        "#ECEFF1", "#37474F")
    box(7.05, 0.35, 6.05, 1.55, "三个核心想法",
        "① 先学会预测“世界会怎样变化”，再在想象里反复试错，减少真实碰撞\n"
        "② 不让网络从零学物理：以恒速运动为先验，只学习偏离它的那部分\n"
        "③ 把安全写成约束而不是一个固定惩罚，让 λ 随违约程度自动升降",
        "#F5F7FA", "#455A64", bsize=9.8, align="left")

    arrow(2.88, 3.62, 3.37, 3.62, "$o_t$", dy_lbl=0.24)
    arrow(1.52, 2.57, 1.52, 2.08, "存入", dy_lbl=0.0)
    arrow(2.88, 1.18, 3.37, 1.18, "序列", dy_lbl=0.22)
    arrow(4.92, 2.30, 4.92, 1.98, "$h_t, z_t$", dy_lbl=0.0)
    arrow(6.48, 3.50, 6.97, 3.50, "$s_t$", dy_lbl=0.24)
    arrow(10.08, 3.50, 10.52, 3.50, "$\\pi(a|s)$", dy_lbl=0.24)

    ax.plot([11.85, 11.85, 1.52, 1.52], [4.74, 5.22, 5.22, 4.80], color="#00695C", lw=2.2)
    ax.annotate("", xy=(1.52, 4.72), xytext=(1.52, 4.95),
                arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color="#00695C", lw=2.2))
    ax.text(6.7, 5.22, "执行元动作 $a_t$（每 0.5 s 决策一次，闭环交互）", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color="#00695C",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#00695C", lw=1.0))

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig01_architecture_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig02_gate_g1():
    """Fig 2: environment check — aggressive cut-in matrix + value of style information."""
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
    axes[0].set_xlabel("切入时与后车的初始间隙", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("相对速度（自车 - 后车）", fontsize=12, fontweight="bold")
    axes[0].set_title("A. 切入激进车前方的碰撞率（%）\n（切入保守车前方：15 种情形均为 0%）", fontsize=12.5, fontweight="bold")
    for i in range(3):
        for j in range(5):
            axes[0].text(j, i, f"{mat[i,j]:.0f}%", ha="center", va="center",
                         color="white" if mat[i,j] >= 60 else "#1A1A1A", fontsize=11, fontweight="bold")
    cbar = plt.colorbar(im, ax=axes[0]); cbar.set_label("碰撞率（%）", fontsize=11)

    ag = sorted(g1["voi_agnostic"].items(), key=lambda kv: kv[1]["ego_fault_rate"])
    aw = sorted(g1["voi_aware"].items(), key=lambda kv: kv[1]["ego_fault_rate"])
    ax1 = axes[1]
    ax1.plot([r["ego_fault_rate"]*100 for _, r in ag], [r["mean_speed"] for _, r in ag],
             "-o", color="#D55E00", lw=2.4, ms=7, label="不看风格（统一间隙阈值）")
    ax1.plot([r["ego_fault_rate"]*100 for _, r in aw], [r["mean_speed"] for _, r in aw],
             "-s", color="#009E73", lw=2.6, ms=7.5, label="知道风格（按风格调整间隙）")
    best_aw = g1["voi_aware"]["aware_c4_n12_a26"]
    ax1.annotate("22.49 m/s 下 0% 碰撞\n（又快又安全）",
                 xy=(best_aw["ego_fault_rate"]*100, best_aw["mean_speed"]),
                 xytext=(2.3, 22.62), fontsize=10.5, fontweight="bold", color="#00695C",
                 arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.6))
    ax1.set_xlabel("自车全责碰撞率（%）", fontsize=12, fontweight="bold")
    ax1.set_ylabel("平均车速（m/s）", fontsize=12, fontweight="bold")
    ax1.set_title("B. 知道他车风格有多大价值？\n（每个点 100 个配对回合）", fontsize=12.5, fontweight="bold")
    ax1.grid(True, alpha=0.25); ax1.legend(fontsize=10.5, loc="lower right")
    ax1.tick_params(labelsize=11)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig02_gate_g1_voi_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig_gate_g3():
    """World-model prediction error vs constant-velocity extrapolation (from gate_g3_results.json)."""
    res = json.load(open(os.path.join(RES_DIR, "gate_g3", "gate_g3_results.json"), "r", encoding="utf-8"))
    d, ol = res["decomp_1step"], res["open_loop"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    axes[0].plot(ol["horizon"], ol["residual_prior_m"], "-o", color="#009E73", lw=2.4, ms=4.8, label="残差世界模型（本文）")
    axes[0].plot(ol["horizon"], ol["cv_baseline_m"], "--s", color="#E69F00", lw=2.1, ms=4.2, label="恒速外推（CV）")
    axes[0].plot(ol["horizon"], ol["direct_prior_m"], ":^", color="#D55E00", lw=1.9, ms=4.2, label="直接解码（v1 做法）")
    axes[0].set_xlabel("连续想象步数 k（每步 0.5 s）", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("他车位置预测误差 RMSE（m）", fontsize=11.5, fontweight="bold")
    axes[0].set_title(f"A. 纯开环想象误差随步数增长（{d['n_sequences']} 条序列）", fontsize=12.2, fontweight="bold")
    axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=10)

    bars_lbl = ["后验重构", "直接解码\n先验", "恒速外推\n(CV)", "残差先验\n（本文）"]
    bars_val = [d["posterior_recon_persistent_m"], d["prior_direct_persistent_m"],
                d["cv_baseline_persistent_m"], d["prior_residual_persistent_m"]]
    bars_col = ["#0072B2", "#D55E00", "#E69F00", "#009E73"]
    b = axes[1].bar(bars_lbl, bars_val, color=bars_col, alpha=0.88)
    for rect, v in zip(b, bars_val):
        axes[1].text(rect.get_x() + rect.get_width() / 2, v + 0.15, f"{v:.2f} m", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylabel("1 步位置误差 RMSE（m）", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. 单步预测误差：残差先验比恒速外推低 61.5%", fontsize=12.2, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", labelsize=10.5)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_gate_g3_wm_diag.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig03_e1_main(summary):
    """Fig 3: E1 main comparison, dot-whisker with 95% CI."""
    order = ["safe_dreamer_oracle", "safe_dreamer", "dreamer_wo_lag", "ppo", "ppo_lag",
             "recurrent_ppo", "recurrent_ppo_lag", "dqn"]
    y = np.arange(len(order))[::-1]
    e1 = summary["E1"]
    rules = summary["E1_rules"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=200, sharey=True)

    ax = axes[0]
    for yi, m in zip(y, order):
        d = e1[m]["ego_fault_rate"]
        mu, lo, hi = d["mean"]*100, d["ci_lo"]*100, d["ci_hi"]*100
        ax.errorbar(mu, yi, xerr=[[mu-lo], [hi-mu]], fmt="o", color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=2.4, capsize=4.5, ms=8.5, zorder=4)
        ax.text(hi + 1.8, yi, f"{mu:.1f}%", va="center", fontsize=10, fontweight="bold", color=COLORS[m])
    ax.axvline(rules["idm_same_obs"]["ego_fault_rate"]*100, color=COLORS["idm_same_obs"], ls=":", lw=1.8, label="规则基线（同观测）8.0%")
    ax.set_xlabel("自车全责碰撞率（%）\n越低越安全", fontsize=11.5, fontweight="bold")
    ax.set_title("A. 安全性", fontsize=12.5, fontweight="bold")
    ax.set_xlim(-2, 114); ax.grid(True, axis="x", alpha=0.25); ax.legend(loc="upper right", fontsize=9.5)

    ax = axes[1]
    for yi, m in zip(y, order):
        d = e1[m]["mean_return"]
        mu, lo, hi = d["mean"], d["ci_lo"], d["ci_hi"]
        ax.errorbar(mu, yi, xerr=[[mu-lo], [hi-mu]], fmt="s", color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=2.4, capsize=4.5, ms=8.0, zorder=4)
        ax.text(hi + 0.6, yi, f"{mu:.2f}", va="center", fontsize=10, fontweight="bold", color=COLORS[m])
    ax.axvline(rules["idm_same_obs"]["mean_return"], color=COLORS["idm_same_obs"], ls=":", lw=1.8, label="规则基线（同观测）29.29")
    ax.set_xlabel("平均回合回报\n越高越好", fontsize=11.5, fontweight="bold")
    ax.set_title("B. 任务回报", fontsize=12.5, fontweight="bold")
    ax.set_xlim(-2, 33); ax.grid(True, axis="x", alpha=0.25); ax.legend(loc="lower right", fontsize=9.3)

    ax = axes[2]
    for yi, m in zip(y, order):
        d = e1[m]["cum_ef_collisions"]
        mu, lo, hi = d["mean"], d["ci_lo"], d["ci_hi"]
        ax.errorbar(mu, yi, xerr=[[mu-lo], [hi-mu]], fmt="D", color=COLORS[m], ecolor=COLORS[m],
                    elinewidth=2.4, capsize=4.5, ms=7.5, zorder=4)
        ax.text(hi * 1.07 + 60, yi, f"{mu:,.0f}", va="center", fontsize=10, fontweight="bold", color=COLORS[m])
    ax.set_xscale("log")
    ax.set_xlabel("训练期间累计全责碰撞次数\n对数坐标，越低越好", fontsize=11.5, fontweight="bold")
    ax.set_title("C. 学习过程中付出的“试错代价”", fontsize=12.5, fontweight="bold")
    ax.set_xlim(600, 35000); ax.grid(True, axis="x", alpha=0.25)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[m] for m in order], fontsize=11, fontweight="bold")
    for a in axes:
        a.tick_params(labelsize=10.5)

    fig.suptitle(f"E1 主对比：训练 150k 步后的最终表现（{CI_NOTE}）", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig03_e1_main_2x2_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig04_learning_curves():
    """Fig 4: learning curves (150k + 500k continuation for PPO-Lag & RecPPO-Lag)."""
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
        lbl = LABELS[m] + ("（续训到 500k）" if ext500 else "")
        col = COLORS[m]
        axes[0].plot(xs, np.array(mu["ego_fault_rate"])*100, ls=ls, lw=lw, color=col, label=lbl)
        axes[0].fill_between(xs, np.array(lo["ego_fault_rate"])*100, np.array(hi["ego_fault_rate"])*100, color=col, alpha=0.13)
        axes[1].plot(xs, mu["mean_return"], ls=ls, lw=lw, color=col, label=lbl)
        axes[1].fill_between(xs, lo["mean_return"], hi["mean_return"], color=col, alpha=0.13)
        axes[2].plot(xs, mu["cum_ef_collisions"], ls=ls, lw=lw, color=col, label=lbl)
        axes[2].fill_between(xs, lo["cum_ef_collisions"], hi["cum_ef_collisions"], color=col, alpha=0.13)

    for ax in axes:
        ax.axvline(150, color="#607D8B", ls="-.", lw=1.3, alpha=0.8)
        ax.text(154, ax.get_ylim()[1]*0.90, "150k\n主预算", fontsize=9, color="#455A64")
        ax.set_xlabel("真实环境交互步数（×1000）", fontsize=11.5, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=10.5)

    axes[0].set_ylabel("训练中全责碰撞率（%）", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. 安全性如何随训练提升", fontsize=12.2, fontweight="bold")
    axes[1].set_ylabel("训练中平均回合回报", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. 回报如何随训练提升（阴影为 95% 置信区间）", fontsize=12.2, fontweight="bold")
    axes[2].set_ylabel("累计全责碰撞次数", fontsize=11.5, fontweight="bold")
    axes[2].set_title("C. 学会之前一共撞了多少次", fontsize=12.2, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=10.2, frameon=True)
    fig.suptitle("样本效率：世界模型 150k 步 vs 无模型方法续训到 500k 步",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    fig.savefig(os.path.join(FIG_DIR, "fig04_e1_learning_curves_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig05_e2_intent(summary):
    """Fig 5: intent inference — linear probe + behavioral fingerprint."""
    e2 = summary["E2"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)

    p_keys = ["rand_rssm", "single", "stack4", "rssm", "rppo_lstm"]
    p_lbls = ["未训练\nRSSM", "单帧\n观测", "4 帧\n堆叠", "训练后 RSSM\n（本文）", "RecPPO-Lag\nLSTM"]
    p_cols = ["#B0BEC5", "#777777", "#56B4E9", "#009E73", "#CC79A7"]
    accs = [e2["probes"][k]["overall_acc"]*100 for k in p_keys]
    stds = [e2["probes"][k]["std_acc"]*100 for k in p_keys]
    x = np.arange(len(p_keys))
    bars = axes[0].bar(x, accs, yerr=stds, capsize=4.5, color=p_cols, alpha=0.90, edgecolor="#222222", lw=0.8)
    axes[0].axhline(33.3, color="#D55E00", ls=":", lw=1.4, label="随机猜测 33.3%")
    axes[0].axhline(40.0, color="#455A64", ls="--", lw=1.3, label="总猜多数类 40.0%")
    for b, v, sd in zip(bars, accs, stds):
        axes[0].text(b.get_x() + b.get_width()/2, v + sd + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(p_lbls, fontsize=9.8)
    axes[0].set_ylim(0, 74); axes[0].set_ylabel("三分类风格探针准确率（%）", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. 隐状态里能“读出”他车风格吗？", fontsize=12.0, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.25); axes[0].legend(fontsize=9, loc="upper left")

    age_lbls = ["1-2", "3-5", "6-10", "11-20", "21+"]
    for k, lbl, col, mk in [
        ("rppo_lstm", "RecPPO-Lag LSTM", "#CC79A7", "s"),
        ("rssm", "训练后 RSSM（本文）", "#009E73", "o"),
        ("single", "单帧观测", "#777777", "^"),
        ("rand_rssm", "未训练 RSSM", "#B0BEC5", "x"),
    ]:
        ys = [e2["probes"][k]["by_age"][a]["mean_acc"]*100 for a in age_lbls if a in e2["probes"][k]["by_age"]]
        axes[1].plot(range(len(ys)), ys, f"-{mk}", color=col, lw=2.2, ms=6.5, label=lbl)
    axes[1].set_xticks(range(len(age_lbls))); axes[1].set_xticklabels([f"{a}\n步" for a in age_lbls], fontsize=10)
    axes[1].set_xlabel("这辆车已被连续观察的时长（每步 0.5 s）", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("探针准确率（%）", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. 观察越久，推断越准", fontsize=12.0, fontweight="bold")
    axes[1].set_ylim(25, 82); axes[1].grid(True, alpha=0.25); axes[1].legend(fontsize=9.3)

    fp = e2["fingerprints"]
    styles = ["conservative", "normal", "aggressive"]
    x3 = np.arange(3); w = 0.34
    sd_5 = [fp["safe_dreamer"][st]["5-15m"]["lc_rate"]*100 for st in styles]
    sd_15 = [fp["safe_dreamer"][st]["15-25m"]["lc_rate"]*100 for st in styles]
    b1 = axes[2].bar(x3 - w/2, sd_5, w, color="#009E73", alpha=0.88, label="后方间隙 5–15 m")
    b2 = axes[2].bar(x3 + w/2, sd_15, w, color="#0072B2", alpha=0.88, label="后方间隙 15–25 m")
    for b, v in zip(list(b1) + list(b2), sd_5 + sd_15):
        axes[2].text(b.get_x() + b.get_width()/2, v + 0.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[2].set_xticks(x3); axes[2].set_xticklabels(["保守车\n（会让行）", "普通车", "激进车\n（会阻挡）"], fontsize=10.5)
    axes[2].set_ylabel("发起变道的比例（%）", fontsize=11.5, fontweight="bold")
    axes[2].set_title("C. 本文策略对不同后车的变道倾向", fontsize=12.0, fontweight="bold")
    axes[2].set_ylim(0, 8.2); axes[2].grid(True, axis="y", alpha=0.25); axes[2].legend(fontsize=9.3)

    fig.suptitle("意图推断：记忆中是否编码了看不见的他车风格？（PPO-Lag 几乎从不变道，变道率 0%）",
                 fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig05_e2_intent_inference_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig06_e3_ablations(summary):
    """Fig 6: component ablations."""
    e3 = summary["E3"]
    order = [
        ("safe_dreamer", "完整方法（本文）", "#009E73"),
        ("fixed_lambda_1", "固定 λ = 1（去掉 PID 自适应）", "#0072B2"),
        ("wo_slot_tracking", "去掉持久槽位跟踪", "#56B4E9"),
        ("mlp_encoder", "MLP 编码器（去掉实体注意力）", "#CC79A7"),
        ("wo_risk_sampling", "去掉风险偏置采样", "#E69F00"),
        ("wo_cost_weighting", "去掉代价损失加权", "#D55E00"),
        ("dreamer_wo_lag", "去掉安全约束（λ = 0）", "#B71C1C"),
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
        axes[1].text(hi_r + 0.5, yi, f"{mu_r:.2f}（车速 {e3[k]['mean_speed']['mean']:.1f}）", va="center", fontsize=9.8, fontweight="bold", color=col)

    axes[0].axvline(e3["safe_dreamer"]["ego_fault_rate"]["mean"]*100, color="#009E73", ls=":", lw=1.6, alpha=0.8)
    axes[1].axvline(e3["safe_dreamer"]["mean_return"]["mean"], color="#009E73", ls=":", lw=1.6, alpha=0.8)
    axes[0].set_yticks(y); axes[0].set_yticklabels([x[1] for x in order], fontsize=11, fontweight="bold")
    axes[0].set_xlabel("自车全责碰撞率（%）", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("平均回合回报", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. 去掉每个组件后安全性的变化", fontsize=12.5, fontweight="bold")
    axes[1].set_title("B. 回报与车速的权衡", fontsize=12.5, fontweight="bold")
    axes[0].set_xlim(0, 48); axes[1].set_xlim(4, 28)
    for a in axes:
        a.grid(True, axis="x", alpha=0.25); a.tick_params(labelsize=10.5)

    fig.suptitle(f"E3 消融实验：每个设计到底起了什么作用？（{CI_NOTE}）", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig06_e3_ablations_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig07_e4_horizon(summary):
    """Fig 7: open-loop error vs CV and closed-loop horizon scan."""
    ol = summary["E4_open_loop"]["safe_dreamer"]
    hs = np.array(ol[0]["open_loop"]["horizon"])
    res_mat = np.array([x["open_loop"]["residual_prior_m"] for x in ol])
    cv_mat = np.array([x["open_loop"]["cv_baseline_m"] for x in ol])
    dir_mat = np.array([x["open_loop"]["direct_prior_m"] for x in ol])

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=200)
    ax0 = axes[0]
    for arr, col, ls, mk, lbl in [
        (res_mat, "#009E73", "-", "o", "残差世界模型（本文）"),
        (cv_mat, "#E69F00", "--", "s", "恒速外推（CV）"),
        (dir_mat, "#D55E00", ":", "^", "直接解码"),
    ]:
        mu = arr.mean(axis=0); sd = arr.std(axis=0)
        ax0.plot(hs, mu, ls=ls, marker=mk, markevery=2, color=col, lw=2.4, ms=5.5, label=lbl)
        ax0.fill_between(hs, mu - 1.96*sd/np.sqrt(len(arr)), mu + 1.96*sd/np.sqrt(len(arr)), color=col, alpha=0.14)
    ax0.axvline(5, color="#0072B2", ls="-.", lw=1.4, alpha=0.8)
    ax0.annotate("H = 5 时闭环最安全\n（此时误差约 5.4 m）", xy=(5, 5.4), xytext=(12.5, 3.0), fontsize=9.8,
                 color="#0072B2", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.3))
    ax0.set_xlabel("连续想象步数 k（每步 0.5 s）", fontsize=11.5, fontweight="bold")
    ax0.set_ylabel("他车位置预测误差 RMSE（m）", fontsize=11.5, fontweight="bold")
    ax0.set_title("A. 想象得越远，误差越大", fontsize=12.2, fontweight="bold")
    ax0.grid(True, alpha=0.25); ax0.legend(fontsize=10, loc="upper left")
    ax0.tick_params(labelsize=10.5)

    H_vals = [3, 5, 10, 15, 25]
    e4 = summary["E4"]
    rets = [e4[f"H{h}"]["mean_return"]["mean"] for h in H_vals]
    r_lo = [e4[f"H{h}"]["mean_return"]["ci_lo"] for h in H_vals]
    r_hi = [e4[f"H{h}"]["mean_return"]["ci_hi"] for h in H_vals]
    efs = [e4[f"H{h}"]["ego_fault_rate"]["mean"]*100 for h in H_vals]
    e_lo = [e4[f"H{h}"]["ego_fault_rate"]["ci_lo"]*100 for h in H_vals]
    e_hi = [e4[f"H{h}"]["ego_fault_rate"]["ci_hi"]*100 for h in H_vals]

    ax1 = axes[1]
    l1 = ax1.errorbar(H_vals, efs, yerr=[np.array(efs)-np.array(e_lo), np.array(e_hi)-np.array(efs)],
                      fmt="-o", color="#D55E00", lw=2.5, ms=7.5, capsize=4.5, label="全责碰撞率（%，左轴）")
    ax1.set_xlabel("想象时域 H（步）", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("自车全责碰撞率（%）", fontsize=11.5, fontweight="bold", color="#D55E00")
    ax1.tick_params(axis="y", labelcolor="#D55E00", labelsize=10.5)
    ax1.set_xticks(H_vals); ax1.set_ylim(0, 31); ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    l2 = ax2.errorbar(H_vals, rets, yerr=[np.array(rets)-np.array(r_lo), np.array(r_hi)-np.array(rets)],
                      fmt="--s", color="#009E73", lw=2.4, ms=7.0, capsize=4.5, label="平均回报（右轴）")
    ax2.set_ylabel("平均回合回报", fontsize=11.5, fontweight="bold", color="#009E73")
    ax2.tick_params(axis="y", labelcolor="#009E73", labelsize=10.5)
    ax2.set_ylim(6, 26)
    ax1.annotate("H = 25 时超出安全预算\n（代价 0.059 > 0.040）", xy=(25, 16.4), xytext=(14.5, 24.5),
                 fontsize=10, fontweight="bold", color="#B71C1C",
                 arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.5))
    ax1.set_title("B. 想象时域对闭环安全与回报的影响", fontsize=12.2, fontweight="bold")
    lines = [l1, l2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=10)

    fig.suptitle("E4 想象时域：模型比恒速外推准，但想得太远反而不安全",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig07_e4_horizon_and_openloop_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig08_e5_ood(summary):
    """Fig 8: OOD generalization."""
    e5 = summary["E5"]
    methods = ["safe_dreamer", "dreamer_wo_lag", "ppo_lag", "recurrent_ppo_lag", "idm_same_obs"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)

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
    axes[0].text(41.5, 44, "训练时\n（40%）", fontsize=9.5, color="#455A64")
    axes[0].set_xlabel("激进车比例（%）", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("自车全责碰撞率（%）", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. 激进车越来越多（0–90%）", fontsize=12.0, fontweight="bold")
    axes[0].set_ylim(0, 52); axes[0].grid(True, alpha=0.25)

    noise_x = [0, 1, 2]
    noise_lbl = ["无噪声", "中等噪声\n(σ=0.03, 丢失 5%)", "强噪声\n(σ=0.06, 丢失 15%)"]
    for m in methods:
        y0 = summary["E1_rules"]["idm_same_obs"]["ego_fault_rate"]*100 if m == "idm_same_obs" else summary["E1"][m]["ego_fault_rate"]["mean"]*100
        y1 = e5["noise_03"][m]["ego_fault_rate"]["mean"]*100
        y2 = e5["noise_06"][m]["ego_fault_rate"]["mean"]*100
        ls = ":" if m == "idm_same_obs" else "-"
        lw = 2.8 if m in ("safe_dreamer", "idm_same_obs") else 2.0
        axes[1].plot(noise_x, [y0, y1, y2], ls=ls, marker="s", ms=6.5, lw=lw, color=COLORS[m], label=LABELS[m])
    axes[1].annotate("规则方法在强噪声下崩溃\n（8% → 72%）", xy=(2, 72.0), xytext=(0.55, 67),
                     fontsize=10, fontweight="bold", color="#222222",
                     arrowprops=dict(arrowstyle="->", color="#222222", lw=1.4))
    axes[1].set_xticks(noise_x); axes[1].set_xticklabels(noise_lbl, fontsize=10)
    axes[1].set_ylabel("自车全责碰撞率（%）", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. 传感器噪声与目标丢失", fontsize=12.0, fontweight="bold")
    axes[1].set_ylim(0, 82); axes[1].grid(True, alpha=0.25)

    sc_keys = ["alpha_00", "sudden_brake", "dense_38"]
    sc_lbls = ["去掉风格线索\n(α = 0)", "未见过的急刹\n（8%）", "更密的车流\n（38 辆）"]
    x3 = np.arange(3); w = 0.19
    sub_m = ["safe_dreamer", "ppo_lag", "recurrent_ppo_lag", "idm_same_obs"]
    for idx, m in enumerate(sub_m):
        ys = [e5[sc][m]["ego_fault_rate"]["mean"]*100 for sc in sc_keys]
        axes[2].bar(x3 + (idx - 1.5)*w, ys, w, color=COLORS[m], alpha=0.88, label=LABELS[m])
    axes[2].set_xticks(x3); axes[2].set_xticklabels(sc_lbls, fontsize=10)
    axes[2].set_ylabel("自车全责碰撞率（%）", fontsize=11.5, fontweight="bold")
    axes[2].set_title("C. 其他分布外情形", fontsize=12.0, fontweight="bold")
    axes[2].set_ylim(0, 68); axes[2].grid(True, axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=5, fontsize=10, frameon=True)
    fig.suptitle("E5 分布外泛化：不重新训练，直接换一个更难的世界",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig08_e5_ood_continuous_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig09_e6_safety(summary):
    """Fig 9: safety-layer attribution."""
    e6 = summary["E6"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=200)

    policies = ["safe_dreamer", "ppo", "recurrent_ppo_lag", "keep_lane"]
    p_lbls = ["Safe-Dreamer\n（本文）", "PPO\n（无约束）", "RecPPO-Lag", "一直保持车道\n（平凡策略）"]
    x = np.arange(4); w = 0.27
    none_y = [e6["std"][f"{p}__none"]["ego_fault_rate"]["mean"]*100 for p in policies]
    ttc_y = [e6["std"][f"{p}__rule_ttc"]["ego_fault_rate"]["mean"]*100 for p in policies]
    b1 = axes[0].bar(x - w/2, none_y, w, color="#78909C", alpha=0.90, label="不加护盾")
    b2 = axes[0].bar(x + w/2, ttc_y, w, color="#009E73", alpha=0.92, label="+ TTC 规则护盾")
    im_y = e6["std"]["safe_dreamer__imag_filter"]["ego_fault_rate"]["mean"]*100
    b3 = axes[0].bar([0 + 1.5*w], [im_y], w, color="#D55E00", alpha=0.92, label="+ 单模型想象拦截")
    for b, v in zip(list(b1) + list(b2) + list(b3), none_y + ttc_y + [im_y]):
        axes[0].text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(p_lbls, fontsize=10.5)
    axes[0].set_ylabel("自车全责碰撞率（%）", fontsize=11.5, fontweight="bold")
    axes[0].set_title("A. 标准车流：安全来自策略还是护盾？", fontsize=12.2, fontweight="bold")
    axes[0].set_ylim(0, 102); axes[0].grid(True, axis="y", alpha=0.25); axes[0].legend(fontsize=10, loc="upper left")

    scs = ["std", "aggr70", "dense40"]
    sc_lbls = ["标准车流\n（40% 激进）", "70% 激进车", "高密度\n（40 辆）"]
    x3 = np.arange(3); w3 = 0.25
    for idx, (mode, col, lbl) in enumerate([
        ("none", "#78909C", "本文策略（无护盾）"),
        ("rule_ttc", "#009E73", "本文 + TTC 规则护盾"),
        ("imag_filter", "#D55E00", "本文 + 单模型想象拦截"),
    ]):
        ys = [e6[sc][f"safe_dreamer__{mode}"]["ego_fault_rate"]["mean"]*100 for sc in scs]
        bars = axes[1].bar(x3 + (idx - 1)*w3, ys, w3, color=col, alpha=0.90, label=lbl)
        for b, v in zip(bars, ys):
            axes[1].text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x3); axes[1].set_xticklabels(sc_lbls, fontsize=10.8)
    axes[1].set_ylabel("自车全责碰撞率（%）", fontsize=11.5, fontweight="bold")
    axes[1].set_title("B. 不同车流下护盾的效果", fontsize=12.2, fontweight="bold")
    axes[1].set_ylim(0, 72); axes[1].grid(True, axis="y", alpha=0.25); axes[1].legend(fontsize=10, loc="upper left")

    fig.suptitle("E6 执行期安全层：规则护盾把碰撞率降到 3.0%，只靠模型自己“想象”拦截反而更危险",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig09_e6_safety_layers_v2.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig10_e7_warmstart(summary):
    """Fig 10: expert warm-start vs pure BC vs scratch."""
    e7 = summary["E7"]
    keys = ["bc_5k", "safe_dreamer", "warmstart_5k"]
    lbls = ["纯模仿学习\n（5k 专家数据）", "从零开始\n（150k）", "专家预热\n（5k + 145k）"]
    cols = ["#D55E00", "#0072B2", "#009E73"]
    x = np.arange(3)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), dpi=200)
    for ax, met, sc, title, ylabel in [
        (axes[0], "ego_fault_rate", 100.0, "A. 最终全责碰撞率（%）", "全责碰撞率（%）"),
        (axes[1], "mean_return", 1.0, "B. 最终平均回报", "平均回合回报"),
        (axes[2], "cum_ef_collisions", 1.0, "C. 训练期间累计碰撞", "累计全责碰撞次数"),
    ]:
        mus = [e7[k][met]["mean"]*sc for k in keys]
        lo = [mus[i] - e7[k][met]["ci_lo"]*sc for i, k in enumerate(keys)]
        hi = [e7[k][met]["ci_hi"]*sc - mus[i] for i, k in enumerate(keys)]
        bars = ax.bar(x, mus, yerr=[lo, hi], capsize=5, color=cols, alpha=0.90, edgecolor="#222222", lw=0.8)
        for b, v, h_e in zip(bars, mus, hi):
            fmt = f"{v:.1f}%" if sc == 100 else (f"{v:,.0f}" if met == "cum_ef_collisions" else f"{v:.2f}")
            ax.text(b.get_x() + b.get_width()/2, v + h_e + max(mus)*0.03, fmt, ha="center", va="bottom", fontsize=10.2, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=9.8)
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(0, max(mus)*1.28)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("E7 专家预热：少量示范 + 世界模型自主学习（5k 示范步计入 150k 总预算）",
                 fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig10_e7_warmstart_v2.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    summary = load_summary()
    make_fig01_architecture()
    make_fig02_gate_g1()
    make_fig_gate_g3()
    make_fig03_e1_main(summary)
    make_fig04_learning_curves()
    make_fig05_e2_intent(summary)
    make_fig06_e3_ablations(summary)
    make_fig07_e4_horizon(summary)
    make_fig08_e5_ood(summary)
    make_fig09_e6_safety(summary)
    make_fig10_e7_warmstart(summary)
    print(f"Generated v2 figures in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
