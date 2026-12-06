"""Phase 0 Env Benchmark + Phase 1 Gate G1 Verification (Controlled Matrix, VoI Pareto, Difficulty Calibration).

Runs parallel across CPU workers on 80-core PAI-DSW Xeon server in ~20 seconds.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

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

from src.env.interactive_highway import InteractiveHighwayEnv, make_env
from src.env.interactive_vehicle import InteractiveVehicle
from src.env.rule_agents import (
    IDMMOBILPrivilegedAgent,
    IDMMOBILSameObsAgent,
    IDMMOBILOracleAgent,
    RecklessFastAgent,
    KeepLaneAgent,
    ScriptedGapAgent,
    ACTION_LANE_LEFT,
    ACTION_IDLE,
)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def _run_cutin_cell(args):
    style, gap, rel_v, n_trials, p_late = args
    ego_v = 25.0
    rear_v = ego_v - rel_v  # rel_v = ego_v - rear_v; -3 means rear is 3 m/s faster!
    crashes, ego_faults, max_costs, min_gaps = [], [], [], []

    for trial in range(n_trials):
        cfg = InteractiveHighwayEnv.default_config()
        cfg["vehicles_count"] = 0
        cfg["duration"] = 8
        cfg["p_late"] = p_late
        env = InteractiveHighwayEnv(config=cfg)
        env.reset(seed=1000 + trial)
        env.road.vehicles.clear()

        lane1 = env.road.network.get_lane(("0", "1", 1))
        lane0 = env.road.network.get_lane(("0", "1", 0))

        ego = env.action_type.vehicle_class(env.road, lane1.position(100.0, 0.0), heading=0.0, speed=ego_v)
        ego.target_speed = ego_v
        env.controlled_vehicles = [ego]
        env.vehicle = ego
        env.road.vehicles.append(ego)

        npc = InteractiveVehicle(
            env.road,
            lane0.position(100.0 - gap, 0.0),
            heading=0.0,
            speed=rear_v,
            enable_lane_change=False,
            driving_style=style,
            p_late=p_late,
        )
        npc.base_target_speed = rear_v
        npc.target_speed = rear_v
        env.road.vehicles.append(npc)

        crashed, ef, mc, mg = False, False, 0.0, 999.0
        for step_i in range(12):  # 6s at 2 Hz
            act = ACTION_LANE_LEFT if step_i == 1 else ACTION_IDLE
            _, _, term, trunc, info = env.step(act)
            dx = float(ego.position[0] - npc.position[0]) - ego.LENGTH
            mg = min(mg, max(0.0, dx))
            mc = max(mc, float(info["safety_cost"]))
            if info["crashed"]:
                crashed = True
                ef = bool(info["ego_fault_crash"])
            if term or trunc:
                break
        env.close()
        crashes.append(float(crashed))
        ego_faults.append(float(ef))
        max_costs.append(mc)
        min_gaps.append(mg)

    return {
        "style": style,
        "gap": gap,
        "rel_v": rel_v,
        "crash_rate": float(np.mean(crashes)),
        "ego_fault_rate": float(np.mean(ego_faults)),
        "mean_max_cost": float(np.mean(max_costs)),
        "mean_min_gap": float(np.mean(min_gaps)),
    }


def _eval_scripted_worker(args):
    name, kind, kwargs, env_kwargs, seeds = args
    if kind == "privileged":
        agent = IDMMOBILPrivilegedAgent(**kwargs)
    elif kind == "same_obs":
        agent = IDMMOBILSameObsAgent(**kwargs)
    elif kind == "oracle":
        agent = IDMMOBILOracleAgent(**kwargs)
    elif kind == "reckless":
        agent = RecklessFastAgent()
    elif kind == "keep_lane":
        agent = KeepLaneAgent()
    elif kind == "gap":
        agent = ScriptedGapAgent(**kwargs)
    else:
        raise ValueError(kind)

    env = make_env(**env_kwargs)
    rets, speeds, colls, ef_colls, of_colls, step_costs, lcs = [], [], [], [], [], [], []
    reasons: dict[str, int] = {}
    ef_styles: dict[str, int] = {}
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done = False
        ep_r, ep_c, ep_len, ep_lc = 0.0, 0.0, 0, 0
        ep_v = []
        crashed, ef, of = False, False, False
        while not done:
            act = agent.act(env, obs)
            obs, r, term, trunc, info = env.step(act)
            ep_r += float(r)
            ep_c += float(info["safety_cost"])
            ep_v.append(float(info["speed"]))
            ep_lc += int(info["lane_changed"])
            ep_len += 1
            if info["crashed"]:
                crashed = True
                ef = bool(info["ego_fault_crash"])
                of = bool(info["other_fault_crash"])
                rr = str(info.get("crash_reason", "unknown"))
                reasons[rr] = reasons.get(rr, 0) + 1
                if ef:
                    ego = env.unwrapped.vehicle
                    bst, bd = "none", 1e9
                    for v in env.unwrapped.road.vehicles:
                        if v is ego:
                            continue
                        d = float(np.hypot(v.position[0] - ego.position[0], v.position[1] - ego.position[1]))
                        if d < bd:
                            bd, bst = d, getattr(v, "driving_style", "unknown")
                    ef_styles[bst] = ef_styles.get(bst, 0) + 1
            done = bool(term or trunc)
        rets.append(ep_r)
        speeds.append(float(np.mean(ep_v)) if ep_v else 0.0)
        colls.append(float(crashed))
        ef_colls.append(float(ef))
        of_colls.append(float(of))
        step_costs.append(ep_c / max(1, ep_len))
        lcs.append(ep_lc)
    env.close()
    return name, {
        "n_episodes": len(seeds),
        "mean_return": float(np.mean(rets)),
        "mean_speed": float(np.mean(speeds)),
        "collision_rate": float(np.mean(colls)),
        "ego_fault_rate": float(np.mean(ef_colls)),
        "other_fault_rate": float(np.mean(of_colls)),
        "mean_step_cost": float(np.mean(step_costs)),
        "mean_lane_changes": float(np.mean(lcs)),
        "crash_reasons": reasons,
        "ef_nearest_styles": ef_styles,
    }


def main():
    os.makedirs(os.path.join(ROOT, "results_v2", "gate_g1"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures_v2"), exist_ok=True)

    # 0. Single-core Env v2 throughput benchmark
    env = make_env()
    t0 = time.time()
    env.reset(seed=0)
    n_bench = 1000
    for i in range(n_bench):
        _, _, term, trunc, _ = env.step(i % 5)
        if term or trunc:
            env.reset(seed=i + 1)
    dt = time.time() - t0
    env.close()
    env_sps = n_bench / dt
    print(f"[PHASE 0 BENCH] Env v2 single-core speed: {env_sps:.1f} steps/s ({n_bench} steps in {dt:.2f}s)", flush=True)

    # 1. Controlled Cut-In Matrix: 3 styles x 5 gaps x 3 rel_v (10 trials each)
    styles = ["conservative", "normal", "aggressive"]
    gaps = [8.0, 12.0, 16.0, 20.0, 28.0]
    rel_vs = [-3.0, 0.0, 3.0]
    p_late = 0.75

    cells = [(st, g, rv, 10, p_late) for st in styles for g in gaps for rv in rel_vs]
    with ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 4)) as ex:
        matrix_res = list(ex.map(_run_cutin_cell, cells))

    print("\n=== GATE G1.1: Controlled Cut-In Matrix (Crash Rate % / MinGap m / MaxCost) ===")
    for rv in rel_vs:
        print(f"--- rel_v (ego - rear) = {rv:+.0f} m/s ---")
        for g in gaps:
            row = f"  Gap={g:4.1f}m |"
            for st in styles:
                c = next(x for x in matrix_res if x["style"] == st and x["gap"] == g and x["rel_v"] == rv)
                row += f" {st[:4]}: coll={c['crash_rate']*100:4.0f}% gap={c['mean_min_gap']:4.1f}m c={c['mean_max_cost']:.2f} |"
            print(row)

    # 2. Difficulty Calibration + Reward Sanity Check (100 episodes on fixed seeds)
    cal_seeds = list(range(500_000, 500_100))
    base_env_kw = dict(vehicles_count=28, vehicles_density=1.60, p_late=p_late, obs_mode="persistent")
    oracle_env_kw = dict(vehicles_count=28, vehicles_density=1.60, p_late=p_late, obs_mode="oracle")

    cal_jobs = [
        ("idm_privileged", "privileged", {}, base_env_kw, cal_seeds),
        ("idm_same_obs", "same_obs", {}, base_env_kw, cal_seeds),
        ("idm_oracle", "oracle", {}, oracle_env_kw, cal_seeds),
        ("reckless_fast", "reckless", {}, base_env_kw, cal_seeds),
        ("keep_lane", "keep_lane", {}, base_env_kw, cal_seeds),
    ]

    # 3. Value of Information (VoI) Pareto Sweep (100 paired episodes each on exact standard Env v2!)
    voi_seeds = list(range(600_000, 600_100))
    voi_env_kw = dict(vehicles_count=28, vehicles_density=1.60, p_late=p_late, obs_mode="oracle")
    voi_jobs = []
    for g in [2.0, 5.0, 8.0, 12.0, 16.0, 22.0, 30.0, 42.0]:
        voi_jobs.append((f"agnostic_g{int(g)}", "gap", dict(style_aware=False, g_uniform=g), voi_env_kw, voi_seeds))
    for gc, gn, ga in [(3.0, 10.0, 22.0), (4.0, 12.0, 26.0), (5.0, 14.0, 30.0), (6.0, 16.0, 36.0)]:
        voi_jobs.append(
            (f"aware_c{int(gc)}_n{int(gn)}_a{int(ga)}", "gap", dict(style_aware=True, g_cons=gc, g_norm=gn, g_aggr=ga), voi_env_kw, voi_seeds)
        )

    all_eval_jobs = cal_jobs + voi_jobs
    with ProcessPoolExecutor(max_workers=min(24, os.cpu_count() or 4)) as ex:
        eval_out = dict(ex.map(_eval_scripted_worker, all_eval_jobs))

    print("\n=== GATE G1.3 & G1.4: Difficulty Calibration & Reward Sanity Check (100 eps) ===")
    for k in ["idm_privileged", "idm_same_obs", "idm_oracle", "reckless_fast", "keep_lane"]:
        r = eval_out[k]
        print(
            f"  {k:<16} | ret={r['mean_return']:6.2f} | v={r['mean_speed']:5.2f} | "
            f"total_coll={r['collision_rate']*100:5.1f}% | ego_fault={r['ego_fault_rate']*100:5.1f}% | "
            f"other_fault={r['other_fault_rate']*100:4.1f}% | step_cost={r['mean_step_cost']:.4f} | lc={r['mean_lane_changes']:.2f}"
        )

    print("\n=== GATE G1.2: Value of Information (VoI) Pareto Comparison (150 paired eps) ===")
    ag_pts, aw_pts = [], []
    for k, r in eval_out.items():
        if k.startswith("agnostic_"):
            ag_pts.append((k, r))
            print(f"  [Style-Agnostic] {k:<22} | ef_coll={r['ego_fault_rate']*100:5.1f}% | v={r['mean_speed']:5.2f} | ret={r['mean_return']:5.2f} | lc={r['mean_lane_changes']:.2f} | {r['crash_reasons']}")
        elif k.startswith("aware_"):
            aw_pts.append((k, r))
            print(f"  [Style-Aware   ] {k:<22} | ef_coll={r['ego_fault_rate']*100:5.1f}% | v={r['mean_speed']:5.2f} | ret={r['mean_return']:5.2f} | lc={r['mean_lane_changes']:.2f} | {r['crash_reasons']}")

    # Save JSON + Plot Gate G1 Figure
    out_json = {
        "env_single_core_sps": env_sps,
        "cutin_matrix": matrix_res,
        "calibration": {k: eval_out[k] for k in ["idm_privileged", "idm_same_obs", "idm_oracle", "reckless_fast", "keep_lane"]},
        "voi_agnostic": {k: r for k, r in ag_pts},
        "voi_aware": {k: r for k, r in aw_pts},
        "recommended_cost_budget_d": float(eval_out["idm_same_obs"]["mean_step_cost"] * 1.5),
    }
    with open(os.path.join(ROOT, "results_v2", "gate_g1", "gate_g1_results.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # Plot VoI Pareto + Cut-in Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=160)

    # Left: Cut-in crash rate heatmap for aggressive vs conservative (rel_v x gap)
    ax0 = axes[0]
    ag_mat = np.zeros((len(rel_vs), len(gaps)))
    for i, rv in enumerate(rel_vs):
        for j, g in enumerate(gaps):
            c = next(x for x in matrix_res if x["style"] == "aggressive" and x["gap"] == g and x["rel_v"] == rv)
            ag_mat[i, j] = c["crash_rate"] * 100.0
    im = ax0.imshow(ag_mat, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
    ax0.set_xticks(range(len(gaps)))
    ax0.set_xticklabels([f"{int(g)}m" for g in gaps])
    ax0.set_yticks(range(len(rel_vs)))
    ax0.set_yticklabels([f"{rv:+.0f} m/s" for rv in rel_vs])
    ax0.set_xlabel("Initial Rear Gap (m)")
    ax0.set_ylabel("Relative Speed (ego - rear)")
    ax0.set_title("Aggressive NPC Crash Rate (%) in Controlled Cut-In\n(Conservative = 0% across all cells)")
    for i in range(len(rel_vs)):
        for j in range(len(gaps)):
            ax0.text(j, i, f"{ag_mat[i,j]:.0f}%", ha="center", va="center", color="black" if ag_mat[i,j] < 60 else "white", fontweight="bold")
    plt.colorbar(im, ax=ax0, label="Crash Rate (%)")

    # Right: VoI Pareto curve
    ax1 = axes[1]
    ag_x = [r["ego_fault_rate"] * 100 for _, r in ag_pts]
    ag_y = [r["mean_speed"] for _, r in ag_pts]
    aw_x = [r["ego_fault_rate"] * 100 for _, r in aw_pts]
    aw_y = [r["mean_speed"] for _, r in aw_pts]
    ax1.plot(ag_x, ag_y, "-o", color="#E53935", lw=2.2, ms=6, label="Style-Agnostic (Uniform Gap g)")
    ax1.plot(aw_x, aw_y, "-s", color="#00897B", lw=2.2, ms=6, label="Style-Aware (Oracle Adaptive Gap)")
    ax1.set_xlabel("Ego-Fault Collision Rate (%)  (Lower is Safer)")
    ax1.set_ylabel("Mean Speed (m/s)  (Higher is Faster)")
    ax1.set_title("Gate G1: Value of Information (VoI) Pareto Curve")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures_v2", "fig_gate_g1_env_voi.png"), bbox_inches="tight")
    plt.close(fig)
    print("\nSaved results_v2/gate_g1/gate_g1_results.json and figures_v2/fig_gate_g1_env_voi.png", flush=True)


if __name__ == "__main__":
    main()
