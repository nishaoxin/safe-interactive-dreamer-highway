"""Comprehensive statistical analysis of all v2 experiments (E1, E1_500k, E2, E3, E4, E5, E6, E7).

Follows docs/preregistration.md & PLAN_v2 Section 7 strictly:
- Unit of replication = training seed (N=5), final checkpoint only
- 95% stratified bootstrap CI (10,000 resamples) + IQM for return metrics
- Welch's t-test + bootstrap difference CI + Holm-Bonferroni correction
- Outputs clean console tables AND saves `results_v2/summary_stats.json`
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from src.utils.stats import bootstrap_ci, iqm, compare_two_methods, holm_bonferroni

RES_DIR = os.path.join(ROOT, "results_v2")


def load_final_group(exp: str, method: str, seeds=(0, 1, 2, 3, 4)) -> list[dict]:
    out = []
    for s in seeds:
        p = os.path.join(RES_DIR, exp, method, f"seed{s}", "final_eval.json")
        if os.path.exists(p):
            out.append(json.load(open(p, "r", encoding="utf-8")))
    return out


def load_metrics_group(exp: str, method: str, seeds=(0, 1, 2, 3, 4)) -> dict[int, list[dict]]:
    out = {}
    for s in seeds:
        p = os.path.join(RES_DIR, exp, method, f"seed{s}", "metrics.jsonl")
        if os.path.exists(p):
            rows = []
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            out[s] = rows
    return out


def summarize_records(recs: list[dict]) -> dict:
    if not recs:
        return {}
    metrics = [
        "mean_return",
        "mean_speed",
        "ego_fault_rate",
        "other_fault_rate",
        "collision_rate",
        "mean_step_cost",
        "mean_lane_changes",
        "cum_ef_collisions",
        "cum_collisions",
        "lagrange",
    ]
    out = {"n_seeds": len(recs)}
    for m in metrics:
        vals = [r[m] for r in recs if m in r]
        if vals:
            mean, lo, hi = bootstrap_ci(vals)
            out[m] = {
                "mean": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "std": float(np.std(vals)),
                "iqm": iqm(vals),
                "raw": [float(v) for v in vals],
            }
    return out


def fmt_ci(d: dict, scale: float = 1.0, dec: int = 2) -> str:
    return f"{d['mean']*scale:.{dec}f} [{d['ci_lo']*scale:.{dec}f}, {d['ci_hi']*scale:.{dec}f}]"


def main():
    summary = {}

    # ==================== E1 MAIN TABLE (150k + Rules + 500k) ====================
    print("=" * 115)
    print("E1: MAIN COMPARISON (150k steps, N=5 seeds, 100 paired final test episodes/seed = 500 eps/method)")
    print("=" * 115)
    rule_eval = json.load(open(os.path.join(RES_DIR, "eval", "e1_rule_baselines.json"), "r", encoding="utf-8"))
    summary["E1_rules"] = rule_eval
    for rk in ["idm_privileged", "idm_same_obs", "idm_oracle", "keep_lane"]:
        r = rule_eval[rk]
        print(
            f"  [Rule] {rk:<20} | ret={r['mean_return']:6.2f} | v={r['mean_speed']:5.2f} | "
            f"ef={r['ego_fault_rate']*100:5.1f}% | of={r['other_fault_rate']*100:4.1f}% | "
            f"tot={r['collision_rate']*100:5.1f}% | cost={r['mean_step_cost']:.4f} | lc={r['mean_lane_changes']:.2f}"
        )

    e1_methods = [
        "safe_dreamer",
        "dreamer_wo_lag",
        "safe_dreamer_oracle",
        "recurrent_ppo_lag",
        "recurrent_ppo",
        "ppo_lag",
        "ppo",
        "dqn",
    ]
    summary["E1"] = {}
    for m in e1_methods:
        recs = load_final_group("E1", m)
        st = summarize_records(recs)
        summary["E1"][m] = st
        print(
            f"  {m:<22} | ret={fmt_ci(st['mean_return'],1,2):<20} (IQM={st['mean_return']['iqm']:5.2f}) | "
            f"v={st['mean_speed']['mean']:5.2f} | ef={fmt_ci(st['ego_fault_rate'],100,1):<18}% | "
            f"cost={st['mean_step_cost']['mean']:.4f} | cum_ef={st['cum_ef_collisions']['mean']:6.0f}"
        )

    print("\n--- E1 Asymptotic 500k Continuations ---")
    summary["E1_500k"] = {}
    for m in ["ppo_lag", "recurrent_ppo_lag"]:
        recs = load_final_group("E1_500k", m)
        st = summarize_records(recs)
        summary["E1_500k"][m] = st
        print(
            f"  {m+'_500k':<22} | ret={fmt_ci(st['mean_return'],1,2):<20} (IQM={st['mean_return']['iqm']:5.2f}) | "
            f"v={st['mean_speed']['mean']:5.2f} | ef={fmt_ci(st['ego_fault_rate'],100,1):<18}% | "
            f"cost={st['mean_step_cost']['mean']:.4f} | cum_ef={st['cum_ef_collisions']['mean']:6.0f}"
        )

    # ==================== E1 CHECKPOINTS AT 30k / 50k / 100k / 150k ====================
    print("\n--- E1 Sample Efficiency Trajectory (Online Eval: 30 eps x 5 seeds at 30k / 50k / 100k / 150k) ---")
    summary["E1_checkpoints"] = {}
    for m in ["safe_dreamer", "dreamer_wo_lag", "safe_dreamer_oracle", "recurrent_ppo_lag", "ppo_lag", "recurrent_ppo", "ppo", "dqn"]:
        mg = load_metrics_group("E1", m)
        summary["E1_checkpoints"][m] = {}
        line = f"  {m:<20}"
        for target_step in [30_000, 50_000, 100_000, 150_000]:
            rets, efs, cum_efs = [], [], []
            for s, rows in mg.items():
                if not rows:
                    continue
                best_row = min(rows, key=lambda r: abs(r["step"] - target_step))
                if abs(best_row["step"] - target_step) <= 12_000:
                    rets.append(best_row["mean_return"])
                    efs.append(best_row["ego_fault_rate"])
                    cum_efs.append(best_row["cum_ef_collisions"])
            if rets:
                summary["E1_checkpoints"][m][str(target_step)] = {
                    "ret_mean": float(np.mean(rets)),
                    "ef_mean": float(np.mean(efs)),
                    "cum_ef_mean": float(np.mean(cum_efs)),
                    "ef_raw": [float(x) for x in efs],
                    "ret_raw": [float(x) for x in rets],
                }
                line += f" | @{target_step//1000}k: ret={np.mean(rets):5.1f}, ef={np.mean(efs)*100:4.1f}%"
        print(line)

    # ==================== PLANNED PAIRWISE WELCH T-TESTS + HOLM-BONFERRONI ====================
    print("\n--- Planned Pairwise Hypothesis Tests (Welch t-test + Bootstrap diff CI + Holm-Bonferroni) ---")
    pairs = [
        ("safe_dreamer vs recurrent_ppo_lag (150k)", "safe_dreamer", "recurrent_ppo_lag"),
        ("safe_dreamer vs dreamer_wo_lag (150k)", "safe_dreamer", "dreamer_wo_lag"),
        ("ppo_lag vs ppo (150k)", "ppo_lag", "ppo"),
        ("recurrent_ppo_lag vs recurrent_ppo (150k)", "recurrent_ppo_lag", "recurrent_ppo"),
        ("safe_dreamer_oracle vs safe_dreamer (150k)", "safe_dreamer_oracle", "safe_dreamer"),
    ]
    summary["pairwise_tests"] = {}
    for metric in ["ego_fault_rate", "mean_return", "mean_speed", "cum_ef_collisions"]:
        raw_res = []
        for lbl, a, b in pairs:
            c = compare_two_methods(summary["E1"][a][metric]["raw"], summary["E1"][b][metric]["raw"])
            c["pair"] = lbl
            raw_res.append(c)
        adj_ps = holm_bonferroni([r["p_raw"] for r in raw_res])
        for r, ap in zip(raw_res, adj_ps):
            r["p_holm"] = ap
            r["significant"] = bool(ap < 0.05)
        summary["pairwise_tests"][metric] = raw_res
        print(f"  [Metric: {metric}]")
        for r in raw_res:
            sc = 100.0 if metric == "ego_fault_rate" else 1.0
            unit = "%" if metric == "ego_fault_rate" else ""
            sig = "*SIG*" if r["significant"] else "ns"
            print(
                f"    {r['pair']:<44} | diff={r['diff']*sc:+7.2f}{unit} "
                f"[{r['ci_lo']*sc:+6.2f}, {r['ci_hi']*sc:+6.2f}] | p_raw={r['p_raw']:.4f} | p_holm={r['p_holm']:.4f} ({sig})"
            )

    # Also test H1 specifically at 50k steps!
    h1_ef = compare_two_methods(
        summary["E1_checkpoints"]["safe_dreamer"]["50000"]["ef_raw"],
        summary["E1_checkpoints"]["recurrent_ppo_lag"]["50000"]["ef_raw"],
    )
    h1_ret = compare_two_methods(
        summary["E1_checkpoints"]["safe_dreamer"]["50000"]["ret_raw"],
        summary["E1_checkpoints"]["recurrent_ppo_lag"]["50000"]["ret_raw"],
    )
    summary["H1_50k_test"] = {"ego_fault_rate": h1_ef, "mean_return": h1_ret}
    print(f"  [H1 @50k safe_dreamer vs recppo_lag] ef_diff={h1_ef['diff']*100:+.1f}% (p={h1_ef['p_raw']:.4f}) | ret_diff={h1_ret['diff']:+.2f} (p={h1_ret['p_raw']:.4f})")

    # ==================== E2 INTENT INFERENCE ====================
    print("\n" + "=" * 115)
    print("E2: LATENT STYLE INFERENCE (5-seed Linear Probe + Behavioral Fingerprint + Inference Gap)")
    print("=" * 115)
    e2 = json.load(open(os.path.join(RES_DIR, "eval", "e2_intent_inference.json"), "r", encoding="utf-8"))
    summary["E2"] = e2
    for k, v in e2["probes"].items():
        age_str = " | ".join(f"{ak}:{av['mean_acc']*100:.1f}%" for ak, av in v["by_age"].items())
        print(f"  Probe {k:<10} | acc={v['overall_acc']*100:5.1f}% ± {v['std_acc']*100:4.1f}% | F1={v['macro_f1']:.3f} | by_age: {age_str}")
    print("  Behavioral Fingerprint P(LC into lane | rear_style, gap_bin):")
    for pname, fp in e2["fingerprints"].items():
        row = f"    {pname:<20}"
        for st in ["conservative", "normal", "aggressive"]:
            r5 = fp[st]["5-15m"]["lc_rate"] * 100
            r15 = fp[st]["15-25m"]["lc_rate"] * 100
            row += f" | {st[:4]}(5-15m={r5:4.1f}%, 15-25m={r15:4.1f}%)"
        print(row)

    # Inference gap on return & ego_fault
    for met in ["mean_return", "ego_fault_rate"]:
        no_mem = summary["E1"]["ppo_lag"][met]["mean"]
        hidden = summary["E1"]["safe_dreamer"][met]["mean"]
        oracle = summary["E1"]["safe_dreamer_oracle"][met]["mean"]
        gap = (hidden - no_mem) / (oracle - no_mem) if abs(oracle - no_mem) > 1e-6 else float("nan")
        print(f"  Inference Gap ({met}): ppo_lag={no_mem:.4f}, safe_dreamer={hidden:.4f}, oracle={oracle:.4f} -> ratio={gap*100:.1f}%")

    # ==================== E3 COMPONENT ABLATIONS ====================
    print("\n" + "=" * 115)
    print("E3: COMPONENT ABLATIONS (150k steps, N=5 seeds)")
    print("=" * 115)
    e3_list = [
        ("Full Safe-Dreamer (E1)", "E1", "safe_dreamer"),
        ("w/o Lag (E1)", "E1", "dreamer_wo_lag"),
        ("w/o Cost Weighting", "E3", "wo_cost_weighting"),
        ("w/o Risk Sampling", "E3", "wo_risk_sampling"),
        ("Fixed lambda=1.0", "E3", "fixed_lambda_1"),
        ("MLP Encoder", "E3", "mlp_encoder"),
        ("w/o Slot Tracking", "E3", "wo_slot_tracking"),
    ]
    summary["E3"] = {}
    for lbl, exp, m in e3_list:
        st = summarize_records(load_final_group(exp, m))
        summary["E3"][m] = st
        print(
            f"  {lbl:<24} | ret={fmt_ci(st['mean_return'],1,2):<20} | v={st['mean_speed']['mean']:5.2f} | "
            f"ef={fmt_ci(st['ego_fault_rate'],100,1):<18}% | cost={st['mean_step_cost']['mean']:.4f} | cum_ef={st['cum_ef_collisions']['mean']:6.0f}"
        )

    # ==================== E4 IMAGINATION HORIZON & OPEN-LOOP VS CV ====================
    print("\n" + "=" * 115)
    print("E4: IMAGINATION HORIZON SCAN (H in {3, 5, 10, 15, 25}) & OPEN-LOOP ERROR VS CV")
    print("=" * 115)
    summary["E4"] = {}
    for H, exp, m in [(3, "E4", "H3"), (5, "E4", "H5"), (10, "E4", "H10"), (15, "E1", "safe_dreamer"), (25, "E4", "H25")]:
        st = summarize_records(load_final_group(exp, m))
        summary["E4"][f"H{H}"] = st
        print(
            f"  H={H:<2} | ret={fmt_ci(st['mean_return'],1,2):<20} | v={st['mean_speed']['mean']:5.2f} | "
            f"ef={fmt_ci(st['ego_fault_rate'],100,1):<18}% | cost={st['mean_step_cost']['mean']:.4f}"
        )
    ol_cv = json.load(open(os.path.join(RES_DIR, "eval", "e4_open_loop_cv.json"), "r", encoding="utf-8"))
    summary["E4_open_loop"] = ol_cv
    for mname, seed_list in ol_cv.items():
        res_1 = np.mean([x["decomp_1step"]["prior_residual_persistent_m"] for x in seed_list])
        cv_1 = np.mean([x["decomp_1step"]["cv_baseline_persistent_m"] for x in seed_list])
        dir_1 = np.mean([x["decomp_1step"]["prior_direct_persistent_m"] for x in seed_list])
        auroc = np.mean([x["cost_metrics"]["auroc"] for x in seed_list])
        res_k = np.mean([x["open_loop"]["residual_prior_m"] for x in seed_list], axis=0)
        cv_k = np.mean([x["open_loop"]["cv_baseline_m"] for x in seed_list], axis=0)
        print(
            f"  [Open-Loop {mname}] 1-step: Res={res_1:.3f}m vs CV={cv_1:.3f}m vs Dir={dir_1:.3f}m | AUROC={auroc:.4f} | "
            f"k=5: {res_k[4]:.2f}/{cv_k[4]:.2f}m | k=10: {res_k[9]:.2f}/{cv_k[9]:.2f}m | k=15: {res_k[14]:.2f}/{cv_k[14]:.2f}m | k=25: {res_k[24]:.2f}/{cv_k[24]:.2f}m"
        )

    # ==================== E5 CONTINUOUS OOD ====================
    print("\n" + "=" * 115)
    print("E5: CONTINUOUS OOD GENERALIZATION (Aggressive 0..90%, Density, Noise, Sudden-Brake, Alpha)")
    print("=" * 115)
    e5 = json.load(open(os.path.join(RES_DIR, "eval", "e5_ood_continuous.json"), "r", encoding="utf-8"))
    e5_grouped = defaultdict(lambda: defaultdict(list))
    for k, v in e5.items():
        parts = k.split("__")
        sc = parts[0].replace("E5_", "")
        mname = parts[1]
        e5_grouped[sc][mname].append(v)
    summary["E5"] = {sc: {m: summarize_records(vs) for m, vs in md.items()} for sc, md in e5_grouped.items()}
    for sc in ["aggr_0", "aggr_30", "aggr_50", "aggr_70", "aggr_90", "dense_38", "dense_44", "noise_03", "noise_06", "sudden_brake", "alpha_00", "alpha_05"]:
        if sc not in summary["E5"]:
            continue
        row = f"  {sc:<13}"
        for m in ["idm_same_obs", "safe_dreamer", "dreamer_wo_lag", "recurrent_ppo_lag", "ppo_lag"]:
            if m in summary["E5"][sc]:
                d = summary["E5"][sc][m]
                row += f" | {m[:6]}: ef={d['ego_fault_rate']['mean']*100:4.1f}% r={d['mean_return']['mean']:5.1f}"
        print(row)

    # ==================== E6 SAFETY LAYER ATTRIBUTION ====================
    print("\n" + "=" * 115)
    print("E6: SAFETY-LAYER ATTRIBUTION MATRIX ({none, rule_ttc, imag_filter} x policies x scenarios)")
    print("=" * 115)
    e6 = json.load(open(os.path.join(RES_DIR, "eval", "e6_safety_layers.json"), "r", encoding="utf-8"))
    e6_grouped = defaultdict(lambda: defaultdict(list))
    for k, v in e6.items():
        parts = k.split("__")
        sc = parts[0].replace("E6_", "")
        ms = f"{parts[1]}__{parts[2]}"
        e6_grouped[sc][ms].append(v)
    summary["E6"] = {sc: {ms: summarize_records(vs) for ms, vs in md.items()} for sc, md in e6_grouped.items()}
    for sc in ["std", "aggr70", "dense40"]:
        print(f"  --- Scenario: {sc} ---")
        for ms in sorted(summary["E6"][sc].keys()):
            d = summary["E6"][sc][ms]
            int_r = np.mean([r["intervention_rate"] for r in e6_grouped[sc][ms]]) * 100
            print(
                f"    {ms:<30} | ef={d['ego_fault_rate']['mean']*100:5.1f}% | ret={d['mean_return']['mean']:6.2f} | "
                f"v={d['mean_speed']['mean']:5.2f} | int={int_r:5.2f}%"
            )

    # ==================== E7 SCAFFOLDED WARM-START ====================
    print("\n" + "=" * 115)
    print("E7: SCAFFOLDED EXPERT WARM-START (5k counted inside 150k) vs PURE BC 5k vs 0-WARMSTART")
    print("=" * 115)
    summary["E7"] = {}
    for lbl, exp, m in [("Safe-Dreamer (0 ws, E1)", "E1", "safe_dreamer"), ("Warm-Start 5k (+145k)", "E7", "warmstart_5k"), ("Pure BC 5k", "E7", "bc_5k")]:
        st = summarize_records(load_final_group(exp, m))
        summary["E7"][m] = st
        print(
            f"  {lbl:<24} | ret={fmt_ci(st['mean_return'],1,2):<20} | v={st['mean_speed']['mean']:5.2f} | "
            f"ef={fmt_ci(st['ego_fault_rate'],100,1):<18}% | cum_ef={st['cum_ef_collisions']['mean']:6.0f}"
        )

    with open(os.path.join(RES_DIR, "summary_stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results_v2/summary_stats.json")


if __name__ == "__main__":
    main()
