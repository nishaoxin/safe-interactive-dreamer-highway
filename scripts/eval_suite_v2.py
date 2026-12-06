"""Phase 6 Comprehensive Evaluation Suite (E2 Intent Inference, E4 Open-Loop vs CV, E5 Continuous OOD, E6 Safety Layers).

Runs parallel across up to 48 CPU cores on PAI-DSW after Phase 5+6 training finishes.
Saves all structured JSON outputs into `results_v2/eval/`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from stable_baselines3 import DQN, PPO
from sb3_contrib import RecurrentPPO

from src.env.interactive_highway import make_env
from src.env.rule_agents import (
    IDMMOBILPrivilegedAgent,
    IDMMOBILSameObsAgent,
    IDMMOBILOracleAgent,
    KeepLaneAgent,
    RuleTTCShield,
    ACTION_LANE_LEFT,
    ACTION_LANE_RIGHT,
)
from src.world_model.safe_dreamer import DreamerConfig, SafeInteractiveDreamerV2
from src.world_model.trainer import evaluate_dreamer_v2
from src.baselines.lagrangian_sb3 import evaluate_sb3_policy
from scripts.gate_g3_wm_diag import run_g3_diagnosis

EVAL_SEEDS_100 = list(range(1_000_000, 1_000_100))
EVAL_SEEDS_50 = list(range(1_000_000, 1_000_050))


def _load_model_and_eval_worker(args):
    """Generic parallel evaluation worker for E5 continuous OOD and E6 safety layers."""
    torch.set_num_threads(1)
    tag, kind, ckpt_path, env_kwargs, eval_seeds, shield_mode = args
    rule_shield = RuleTTCShield() if shield_mode == "rule_ttc" else None
    use_imag = shield_mode == "imag_filter"

    env_fn = lambda: make_env(**env_kwargs)

    if kind == "rule_priv":
        agent = IDMMOBILPrivilegedAgent()
        res = _eval_rule(agent, env_fn, eval_seeds, rule_shield)
    elif kind == "rule_same":
        agent = IDMMOBILSameObsAgent()
        res = _eval_rule(agent, env_fn, eval_seeds, rule_shield)
    elif kind == "rule_oracle":
        agent = IDMMOBILOracleAgent()
        res = _eval_rule(agent, env_fn, eval_seeds, rule_shield)
    elif kind == "keep_lane":
        agent = KeepLaneAgent()
        res = _eval_rule(agent, env_fn, eval_seeds, rule_shield)
    elif kind == "dreamer":
        agent = SafeInteractiveDreamerV2.load(ckpt_path, device="cpu")
        res = evaluate_dreamer_v2(agent, env_fn, eval_seeds=eval_seeds, use_imag_filter=use_imag, rule_shield=rule_shield)
    elif kind in ("ppo", "dqn", "rppo"):
        cls = RecurrentPPO if kind == "rppo" else (DQN if kind == "dqn" else PPO)
        model = cls.load(ckpt_path, device="cpu")
        res = evaluate_sb3_policy(model, env_fn, eval_seeds=eval_seeds, is_recurrent=(kind == "rppo"), rule_shield=rule_shield)
    else:
        raise ValueError(kind)
    return tag, res


def _eval_rule(agent, env_fn, eval_seeds, rule_shield=None):
    env = env_fn()
    rets, speeds, colls, efs, ofs, scosts, lcs, ints = [], [], [], [], [], [], [], []
    for s in eval_seeds:
        obs, _ = env.reset(seed=int(s))
        done = False
        er, ec, el, elc, eint, evs = 0.0, 0.0, 0, 0, 0, []
        cr, ef, of = False, False, False
        while not done:
            act = agent.act(env, obs)
            if rule_shield is not None:
                act, inter = rule_shield.filter_action(obs, act)
                eint += int(inter)
            obs, r, term, trunc, info = env.step(act)
            er += float(r); ec += float(info["safety_cost"]); evs.append(float(info["speed"]))
            elc += int(info["lane_changed"]); el += 1
            if info["crashed"]:
                cr = True; ef = bool(info["ego_fault_crash"]); of = bool(info["other_fault_crash"])
            done = bool(term or trunc)
        rets.append(er); speeds.append(float(np.mean(evs))); colls.append(float(cr))
        efs.append(float(ef)); ofs.append(float(of)); scosts.append(ec / max(1, el))
        lcs.append(elc); ints.append(eint / max(1, el))
    env.close()
    return {
        "n_episodes": len(eval_seeds),
        "mean_return": float(np.mean(rets)),
        "mean_speed": float(np.mean(speeds)),
        "collision_rate": float(np.mean(colls)),
        "ego_fault_rate": float(np.mean(efs)),
        "other_fault_rate": float(np.mean(ofs)),
        "mean_step_cost": float(np.mean(scosts)),
        "mean_lane_changes": float(np.mean(lcs)),
        "intervention_rate": float(np.mean(ints)),
    }


@torch.no_grad()
def run_e2_intent_inference(e1_dir: str, out_dir: str):
    """E2 (RQ3): Direct evidence of latent style inference.

    1. Linear Probe predicting nearest adjacent-rear vehicle style (cons/norm/aggr) from:
       - Single-frame observation
       - 4-frame stacked observations
       - Trained Safe-Interactive Dreamer RSSM feature [h_t, z_t]
       - Trained RecurrentPPO-Lag LSTM hidden state
       - Untrained random-init RSSM feature (sanity control)
       Reports overall accuracy/macro-F1 AND accuracy vs observation duration (slot_age bins)!
    2. Behavioral Fingerprint: lane-change initiation rate P(LC into lane | rear_style, rear_gap_bin)
       comparing Safe-Interactive Dreamer vs PPO-Lag (no memory) vs Safe-Dreamer-Oracle!
    3. Style Cue Strength alpha in {0.0, 0.5, 1.0} evaluation scan.
    """
    print("\n>>> [E2] Running Linear Style Probe & Behavioral Fingerprint...", flush=True)
    probe_per_seed = []
    for s in range(5):
        sd_ckpt = os.path.join(e1_dir, "safe_dreamer", f"seed{s}", "ckpt", "final.pt")
        rppo_ckpt = os.path.join(e1_dir, "recurrent_ppo_lag", f"seed{s}", "ckpt", "final.zip")
        if not os.path.exists(sd_ckpt):
            continue

        sd_agent = SafeInteractiveDreamerV2.load(sd_ckpt, device="cpu")
        rand_agent = SafeInteractiveDreamerV2(sd_agent.cfg, device="cpu")  # untrained control
        rppo_model = RecurrentPPO.load(rppo_ckpt, device="cpu") if os.path.exists(rppo_ckpt) else None

        # Collect probe dataset across 60 episodes (train on first 40, test on last 20 -> episode-disjoint!)
        env = make_env()
        records = []
        for ep in range(60):
            obs, info = env.reset(seed=700_000 + s * 1000 + ep)
            st_sd, st_rand = None, None
            pa, f0 = 0, True
            lstm_states = None
            ep_start = np.ones((1,), dtype=bool)
            obs_hist = [obs.copy()] * 4
            done = False

            while not done:
                act, st_sd, _ = sd_agent.act(obs, st_sd, pa, f0, deterministic=True)
                _, st_rand, _ = rand_agent.act(obs, st_rand, pa, f0, deterministic=True)
                rppo_h = None
                if rppo_model is not None:
                    _, lstm_states = rppo_model.predict(obs, state=lstm_states, episode_start=ep_start, deterministic=True)
                    ep_start = np.zeros((1,), dtype=bool)
                    if lstm_states is not None:
                        h_arr = lstm_states[0]
                        rppo_h = np.asarray(h_arr, dtype=np.float32).reshape(-1)

                obs_hist.append(obs.copy())
                obs_hist = obs_hist[-4:]
                sd_feat = st_sd.feat()[0].numpy()
                rand_feat = st_rand.feat()[0].numpy()
                single_flat = obs.reshape(-1)
                stack4_flat = np.concatenate([o.reshape(-1) for o in obs_hist], axis=0)

                styles = info["slot_styles"]
                ages = info["slot_ages"]
                best_idx, best_d = -1, 1e9
                for k in range(len(styles)):
                    if styles[k] >= 0 and obs[k + 1, 0] > 0.5:
                        dx = float(obs[k + 1, 1]) * 100.0
                        dy = abs(float(obs[k + 1, 2]) * 16.0)
                        if -35.0 <= dx <= 45.0 and dy <= 5.5:
                            d = abs(dx) + 2.0 * dy
                            if d < best_d:
                                best_d, best_idx = d, k

                if best_idx >= 0:
                    slot_oh = np.zeros(len(styles), dtype=np.float32)
                    slot_oh[best_idx] = 1.0
                    rec = {
                        "split": "train" if ep < 40 else "test",
                        "style": int(styles[best_idx]),
                        "age": int(ages[best_idx]),
                        "single": np.concatenate([single_flat, slot_oh]),
                        "stack4": np.concatenate([stack4_flat, slot_oh]),
                        "rssm": np.concatenate([sd_feat, slot_oh]),
                        "rand_rssm": np.concatenate([rand_feat, slot_oh]),
                    }
                    if rppo_h is not None:
                        rec["rppo_lstm"] = np.concatenate([rppo_h, obs[best_idx + 1], slot_oh])
                    records.append(rec)

                obs, _, term, trunc, info = env.step(act)
                pa, f0 = act, False
                done = bool(term or trunc)
        env.close()

        train_recs = [r for r in records if r["split"] == "train"]
        test_recs = [r for r in records if r["split"] == "test"]
        y_tr = np.array([r["style"] for r in train_recs])
        y_te = np.array([r["style"] for r in test_recs])
        age_te = np.array([r["age"] for r in test_recs])

        feat_keys = ["single", "stack4", "rssm", "rand_rssm"]
        if all("rppo_lstm" in r for r in records):
            feat_keys.append("rppo_lstm")

        seed_probe = {}
        age_bins = [(1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 20, "11-20"), (21, 999, "21+")]
        for feat_key in feat_keys:
            X_tr = np.stack([r[feat_key] for r in train_recs], 0)
            X_te = np.stack([r[feat_key] for r in test_recs], 0)
            clf = LogisticRegression(max_iter=500, C=0.5)
            clf.fit(X_tr, y_tr)
            preds = clf.predict(X_te)
            by_age = {}
            for lo, hi, lbl in age_bins:
                m = (age_te >= lo) & (age_te <= hi)
                if m.sum() >= 10:
                    by_age[lbl] = {"n": int(m.sum()), "acc": float(accuracy_score(y_te[m], preds[m]))}
            seed_probe[feat_key] = {
                "overall_acc": float(accuracy_score(y_te, preds)),
                "macro_f1": float(f1_score(y_te, preds, average="macro")),
                "by_age": by_age,
            }
        probe_per_seed.append({"seed": s, "results": seed_probe})
        print(
            f"  [E2 Probe s={s}] "
            + " | ".join(f"{k}={seed_probe[k]['overall_acc']*100:.1f}%" for k in feat_keys),
            flush=True,
        )

    if not probe_per_seed:
        print("[E2] No safe_dreamer checkpoints found, skipping.", flush=True)
        return

    # Aggregate probe results across seeds
    probe_results = {}
    all_keys = list(probe_per_seed[0]["results"].keys())
    for k in all_keys:
        accs = [p["results"][k]["overall_acc"] for p in probe_per_seed if k in p["results"]]
        f1s = [p["results"][k]["macro_f1"] for p in probe_per_seed if k in p["results"]]
        age_agg = {}
        for lbl in ["1-2", "3-5", "6-10", "11-20", "21+"]:
            vals = [p["results"][k]["by_age"][lbl]["acc"] for p in probe_per_seed if k in p["results"] and lbl in p["results"][k]["by_age"]]
            if vals:
                age_agg[lbl] = {"mean_acc": float(np.mean(vals)), "std_acc": float(np.std(vals))}
        probe_results[k] = {
            "overall_acc": float(np.mean(accs)),
            "std_acc": float(np.std(accs)),
            "macro_f1": float(np.mean(f1s)),
            "std_f1": float(np.std(f1s)),
            "by_age": age_agg,
        }

    sd_ckpt = os.path.join(e1_dir, "safe_dreamer", "seed0", "ckpt", "final.pt")
    ppo_ckpt = os.path.join(e1_dir, "ppo_lag", "seed0", "ckpt", "final.zip")
    oracle_ckpt = os.path.join(e1_dir, "safe_dreamer_oracle", "seed0", "ckpt", "final.pt")
    sd_agent = SafeInteractiveDreamerV2.load(sd_ckpt, device="cpu")

    # 2. Behavioral Fingerprint: P(initiate LC toward adjacent lane | rear_style, gap_bin)
    def _fingerprint(policy_name: str, kind: str, model_obj, obs_mode: str = "persistent"):
        env_fp = make_env(obs_mode=obs_mode)
        bins = [(5.0, 15.0, "5-15m"), (15.0, 25.0, "15-25m"), (25.0, 40.0, "25-40m")]
        counts = {st: {b[2]: [0, 0] for b in bins} for st in [0, 1, 2]}  # [lc_toward, total]

        for ep in range(80):
            obs, info = env_fp.reset(seed=750_000 + ep)
            st, pa, f0 = None, 0, True
            done = False
            while not done:
                if kind == "dreamer":
                    act, st, _ = model_obj.act(obs, st, pa, f0, deterministic=True)
                else:
                    act, _ = model_obj.predict(obs, deterministic=True)
                    act = int(np.asarray(act).item())

                # Inspect adjacent rear vehicles in left (-1) and right (+1) lanes
                ego_lane = int(round(float(obs[0, 5]) * 3.0))
                styles = info["slot_styles"]
                for d_lane, lc_act in [(-1, ACTION_LANE_LEFT), (1, ACTION_LANE_RIGHT)]:
                    if not (0 <= ego_lane + d_lane < 4):
                        continue
                    # Find closest rear vehicle in candidate lane
                    best_k, best_dr = -1, 1e9
                    for k in range(len(styles)):
                        if styles[k] < 0 or obs[k + 1, 0] < 0.5:
                            continue
                        dx = float(obs[k + 1, 1]) * 100.0
                        dy = float(obs[k + 1, 2]) * 16.0
                        if dx < -2.0 and abs(dy - d_lane * 4.0) < 2.2:
                            dr = -dx
                            if dr < best_dr:
                                best_dr, best_k = dr, k
                    if best_k >= 0:
                        s_id = int(styles[best_k])
                        for lo, hi, blbl in bins:
                            if lo <= best_dr < hi:
                                counts[s_id][blbl][1] += 1
                                if act == lc_act:
                                    counts[s_id][blbl][0] += 1
                                break

                obs, _, term, trunc, info = env_fp.step(act)
                pa, f0 = act, False
                done = bool(term or trunc)
        env_fp.close()
        out = {}
        for s_id, sname in [(0, "conservative"), (1, "normal"), (2, "aggressive")]:
            out[sname] = {
                blbl: {
                    "n": v[1],
                    "lc_rate": float(v[0] / max(1, v[1])),
                }
                for blbl, v in counts[s_id].items()
            }
        return out

    fingerprints = {"safe_dreamer": _fingerprint("safe_dreamer", "dreamer", sd_agent, "persistent")}
    if os.path.exists(ppo_ckpt):
        fingerprints["ppo_lag"] = _fingerprint("ppo_lag", "ppo", PPO.load(ppo_ckpt, device="cpu"), "persistent")
    if os.path.exists(oracle_ckpt):
        fingerprints["safe_dreamer_oracle"] = _fingerprint(
            "safe_dreamer_oracle", "dreamer", SafeInteractiveDreamerV2.load(oracle_ckpt, device="cpu"), "oracle"
        )

    with open(os.path.join(out_dir, "e2_intent_inference.json"), "w", encoding="utf-8") as f:
        json.dump({"probes": probe_results, "probe_per_seed": probe_per_seed, "fingerprints": fingerprints}, f, indent=2)
    print("Saved results_v2/eval/e2_intent_inference.json", flush=True)


def main():
    e1_dir = os.path.join(ROOT, "results_v2", "E1")
    e4_dir = os.path.join(ROOT, "results_v2", "E4")
    out_dir = os.path.join(ROOT, "results_v2", "eval")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    # 0. E1 Rule Baselines on the EXACT 100 paired final test seeds (1_000_000..1_000_099)
    print("\n>>> [E1 Rules] Evaluating 3 Rule Baselines on 100 paired final test seeds...", flush=True)
    rule_jobs = [
        ("idm_privileged", "rule_priv", None, dict(obs_mode="persistent"), EVAL_SEEDS_100, "none"),
        ("idm_same_obs", "rule_same", None, dict(obs_mode="persistent"), EVAL_SEEDS_100, "none"),
        ("idm_oracle", "rule_oracle", None, dict(obs_mode="oracle"), EVAL_SEEDS_100, "none"),
        ("keep_lane", "keep_lane", None, dict(obs_mode="persistent"), EVAL_SEEDS_100, "none"),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rule_res = dict(ex.map(_load_model_and_eval_worker, rule_jobs))
    with open(os.path.join(out_dir, "e1_rule_baselines.json"), "w", encoding="utf-8") as f:
        json.dump(rule_res, f, indent=2)

    # 1. E2 Intent Inference (Probe + Behavioral Fingerprint)
    run_e2_intent_inference(e1_dir, out_dir)

    # 2. E4 Open-Loop Compounding Error vs CV Baseline across all 5 seeds of Safe-Interactive Dreamer
    print("\n>>> [E4] Evaluating Open-Loop Compounding Error vs CV (200+ seqs x 5 seeds)...", flush=True)
    ol_all = {}
    for name, folder in [("safe_dreamer", os.path.join(e1_dir, "safe_dreamer")), ("dreamer_wo_lag", os.path.join(e1_dir, "dreamer_wo_lag"))]:
        seed_res = []
        for s in range(5):
            ckpt = os.path.join(folder, f"seed{s}", "ckpt", "final.pt")
            if os.path.exists(ckpt):
                ag = SafeInteractiveDreamerV2.load(ckpt, device="cuda" if torch.cuda.is_available() else "cpu")
                seed_res.append(run_g3_diagnosis(ag, n_episodes=200, context_len=5, horizon=25))
        if seed_res:
            ol_all[name] = seed_res
    with open(os.path.join(out_dir, "e4_open_loop_cv.json"), "w", encoding="utf-8") as f:
        json.dump(ol_all, f, indent=2)

    # 3. E5 Continuous OOD Scan (Aggressive Ratio 0..90%, Density, Noise/Dropout, Alpha Scan) + E6 Safety Layers
    print("\n>>> [E5 & E6] Running Parallel Continuous OOD & Safety-Layer Evaluations...", flush=True)
    jobs = []
    methods_e5 = [
        ("idm_same_obs", "rule_same", None),
        ("idm_privileged", "rule_priv", None),
        ("safe_dreamer", "dreamer", os.path.join(e1_dir, "safe_dreamer")),
        ("dreamer_wo_lag", "dreamer", os.path.join(e1_dir, "dreamer_wo_lag")),
        ("recurrent_ppo_lag", "rppo", os.path.join(e1_dir, "recurrent_ppo_lag")),
        ("ppo_lag", "ppo", os.path.join(e1_dir, "ppo_lag")),
    ]

    # E5a: Aggressive ratio continuous scan 0% -> 90% (step 10%, 10 points)
    for ag_pct in range(0, 100, 10):
        kw = dict(aggressive_ratio=ag_pct / 100.0)
        for mname, kind, folder in methods_e5:
            if folder is None:
                jobs.append((f"E5_aggr_{ag_pct}__{mname}__s0", kind, None, kw, EVAL_SEEDS_50, "none"))
            else:
                for s in range(5):
                    ext = "pt" if kind == "dreamer" else "zip"
                    ckpt = os.path.join(folder, f"seed{s}", "ckpt", f"final.{ext}")
                    if os.path.exists(ckpt):
                        jobs.append((f"E5_aggr_{ag_pct}__{mname}__s{s}", kind, ckpt, kw, EVAL_SEEDS_50, "none"))

    # E5b: Traffic density, POMDP noise, Sudden-brake OOD, Style cue alpha scan {0.0, 0.5, 1.0}
    extra_scenarios = {
        "dense_38": dict(vehicles_count=38, vehicles_density=1.85),
        "dense_44": dict(vehicles_count=44, vehicles_density=2.10),
        "noise_03": dict(obs_noise_std=0.03, obs_dropout_prob=0.05),
        "noise_06": dict(obs_noise_std=0.06, obs_dropout_prob=0.15),
        "sudden_brake": dict(sudden_brake_prob=0.08),
        "alpha_00": dict(style_cue_alpha=0.0),
        "alpha_05": dict(style_cue_alpha=0.5),
    }
    for sc_name, kw in extra_scenarios.items():
        for mname, kind, folder in methods_e5:
            if folder is None:
                jobs.append((f"E5_{sc_name}__{mname}__s0", kind, None, kw, EVAL_SEEDS_50, "none"))
            else:
                for s in range(5):
                    ext = "pt" if kind == "dreamer" else "zip"
                    ckpt = os.path.join(folder, f"seed{s}", "ckpt", f"final.{ext}")
                    if os.path.exists(ckpt):
                        jobs.append((f"E5_{sc_name}__{mname}__s{s}", kind, ckpt, kw, EVAL_SEEDS_50, "none"))
        if sc_name in ("alpha_00", "alpha_05"):
            oracle_kw = dict(kw, obs_mode="oracle")
            jobs.append((f"E5_{sc_name}__idm_oracle__s0", "rule_oracle", None, oracle_kw, EVAL_SEEDS_50, "none"))
            for s in range(5):
                ckpt = os.path.join(e1_dir, "safe_dreamer_oracle", f"seed{s}", "ckpt", "final.pt")
                if os.path.exists(ckpt):
                    jobs.append((f"E5_{sc_name}__safe_dreamer_oracle__s{s}", "dreamer", ckpt, oracle_kw, EVAL_SEEDS_50, "none"))

    # E6: Safety-Layer Attribution Matrix ({none, rule_ttc, imag_filter} x {safe_dreamer, recppo_lag, ppo, keep_lane})
    e6_scenarios = {"std": {}, "aggr70": dict(aggressive_ratio=0.70), "dense40": dict(vehicles_count=40, vehicles_density=1.95)}
    for sc_name, kw in e6_scenarios.items():
        # Trivial KeepLane control + TTC shield (PLAN_v2 Section 1 #11 & E6!)
        for smode in ["none", "rule_ttc"]:
            jobs.append((f"E6_{sc_name}__keep_lane__{smode}__s0", "keep_lane", None, kw, EVAL_SEEDS_100, smode))
        # Learned policies x shields
        for mname, kind, folder, smodes in [
            ("safe_dreamer", "dreamer", os.path.join(e1_dir, "safe_dreamer"), ["none", "rule_ttc", "imag_filter"]),
            ("recurrent_ppo_lag", "rppo", os.path.join(e1_dir, "recurrent_ppo_lag"), ["none", "rule_ttc"]),
            ("ppo", "ppo", os.path.join(e1_dir, "ppo"), ["none", "rule_ttc"]),
        ]:
            for s in range(5):
                ext = "pt" if kind == "dreamer" else "zip"
                ckpt = os.path.join(folder, f"seed{s}", "ckpt", f"final.{ext}")
                if os.path.exists(ckpt):
                    for smode in smodes:
                        jobs.append((f"E6_{sc_name}__{mname}__{smode}__s{s}", kind, ckpt, kw, EVAL_SEEDS_100, smode))

    print(f"Dispatching {len(jobs)} parallel evaluation jobs across 48 CPU cores...", flush=True)
    with ProcessPoolExecutor(max_workers=min(48, os.cpu_count() or 8)) as ex:
        results_flat = dict(ex.map(_load_model_and_eval_worker, jobs))

    e5_out = {k: v for k, v in results_flat.items() if k.startswith("E5_")}
    e6_out = {k: v for k, v in results_flat.items() if k.startswith("E6_")}
    with open(os.path.join(out_dir, "e5_ood_continuous.json"), "w", encoding="utf-8") as f:
        json.dump(e5_out, f, indent=2)
    with open(os.path.join(out_dir, "e6_safety_layers.json"), "w", encoding="utf-8") as f:
        json.dump(e6_out, f, indent=2)

    print(f"\n=== ALL PHASE 6 EVALUATIONS COMPLETED in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
