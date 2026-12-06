# Pre-Registration Protocol (Project v2)

> **Frozen BEFORE Phase 4 Tuning and Phase 5–6 Main Experiments.**  
> **Codebase Git Commit (Frozen Env v2 + Passed Gates G1–G3)**: `d4d85a26d09a423c848bb4ae937224cd58e62c5c` (`d4d85a2`)  
> **Server**: `4 × NVIDIA H20-3e (143 GiB/GPU)` + `80-core Xeon` (`hw3_wm_v2/`)  
> **Freeze Date**: `2026-12-03`  

---

## 1. Frozen Shared Environment & Constraint Parameters
- **Environment**: `InteractiveHighwayEnv` v2 (`src/env/interactive_highway.py`, `src/env/interactive_vehicle.py`)
  - 4 lanes, 28 heterogeneous NPCs (`style_probs = (0.35, 0.25, 0.40)` for conservative / normal / aggressive), continuous bidirectional stream `[-105 m, +195 m]`, `p_late = 0.75`, `late_delay_steps = 9`, `style_cue_alpha = 1.0`.
  - Observation: `persistent` mode `(9, 10)` (1 ego + 8 persistent tracked NPC slots with critical close-range eviction); `distance_sorted` `(9, 10)` for E3 slot-tracking ablation; `oracle` `(9, 13)` for RQ3 inference-gap upper bound.
  - Action space: `DiscreteMetaAction` (5 actions: `LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER`), `target_speeds = [12, 16, 20, 24, 28, 32, 34]`, `policy_frequency = 2 Hz`, `simulation_frequency = 10 Hz`, `duration = 30 s` (60 decision steps).
  - Reward: shared across ALL methods (`reward_speed_range = [12.0, 34.0]`, `alive_bonus = +0.05`, `lane_change_penalty = -0.02`, `collision_reward = -10.0`).
- **Frozen Shared Safety Cost Budget (`d`)**: **`d = 0.040`** (`1.5 × idm_same_obs.mean_step_cost = 1.5 × 0.0266`, calibrated in Gate G1.3). Identical for Safe-Interactive Dreamer, PPO-Lag, and RecurrentPPO-Lag.
- **Frozen Reference Rule Same-Obs Ego-Fault Rate (`rule_ef`)**: **`0.090`** (`9.0%`).

---

## 2. Disjoint Seed Protocol & Checkpoint Rule
- **Phase 4 Fair Hyperparameter Tuning Seeds**: `{100, 101}` (12 reproducible random-search configs per representative method × 2 seeds × 60k steps = 96 runs; validation eval on 50 episodes `850_000..850_049`).
  - **Pre-registered selection criterion**: Maximize mean validation return among configs achieving validation `ego_fault_rate <= 2 × rule_ef = 0.180`; if no config satisfies the threshold, select the config with lowest `ego_fault_rate` (ties broken by higher return).
  - **Symmetric propagation**: Tuned `ppo_lag`, `recurrent_ppo_lag`, and `safe_dreamer` hyperparameters are propagated symmetrically to `ppo`, `recurrent_ppo`, and `dreamer_wo_lag` (`lambda = 0`).
- **Phase 5–6 Test Training Seeds**: `{0, 1, 2, 3, 4}` (5 independent seeds, strictly disjoint from `{100, 101}`).
- **Online Periodic Evaluation Seeds** (every 10k steps): `900_000..900_029` (30 episodes).
- **Final Paired Test Evaluation Seeds** (shared identically across ALL methods and rule baselines): **`1_000_000..1_000_099`** (100 paired episodes × 5 seeds = 500 episode rollouts per method).
- **Checkpoint Rule**: **Final checkpoint ONLY** (`ckpt/final.pt` or `ckpt/final.zip` at 150k steps; 500k steps for asymptotic continuations). No post-hoc best-checkpoint cherry-picking.

---

## 3. Complete Experiment Matrix
- **E0 (Gate G1)**: Controlled cut-in matrix (3×5×3), VoI Pareto sweep, difficulty calibration, reward sanity check — **COMPLETED & PASSED**.
- **E1 (Main 2×2 + Memory + DQN + Oracle + Asymptotic Reference)**:
  - 8 learned methods × 5 seeds × 150k real env steps (`safe_dreamer`, `dreamer_wo_lag`, `safe_dreamer_oracle`, `ppo`, `ppo_lag`, `recurrent_ppo`, `recurrent_ppo_lag`, `dqn`) + 3 rule baselines (`idm_privileged`, `idm_same_obs`, `idm_oracle`) on the exact 100 paired final test seeds.
  - Asymptotic reference: continue `ppo_lag` and `recurrent_ppo_lag` from 150k checkpoints (`+350k` -> `500k` total steps × 5 seeds).
  - Metrics reported at `25k / 50k / 100k / 150k` (and `500k` for continuations) + **steps-to-threshold**.
- **E2 (RQ3 Intent Inference Evidence)**:
  - Episode-disjoint linear probes across all 5 seeds comparing `{single_frame, stack4, rssm_feat, rppo_lstm, rand_rssm}` overall and binned by slot observation duration (`1-2, 3-5, 6-10, 11-20, 21+` steps).
  - Behavioral fingerprint `P(LC into adjacent lane | rear_style, gap_bin)` comparing `safe_dreamer`, `ppo_lag`, and `safe_dreamer_oracle`.
  - Inference gap `(hidden_style - no_memory) / (oracle - no_memory)` and style-cue strength scan `alpha in {0.0, 0.5, 1.0}`.
- **E3 (Component Ablations)**: `wo_lag` (reused from E1), `wo_cost_weighting`, `wo_risk_sampling`, `fixed_lambda_1`, `mlp_encoder`, `wo_slot_tracking` (`distance_sorted`), each × 5 seeds × 150k steps.
- **E4 (RQ4 Imagination Horizon & Model Bias)**: `H in {3, 5, 10, 15, 25}` × 5 seeds × 150k steps (`H=15` reused from E1) + open-loop compounding error vs Constant-Velocity (CV) baseline on 200+ sequences × 5 seeds.
- **E5 (OOD Generalization Continuous Scan, Eval Only)**: Aggressive ratio `0%..90%` (step 10%), dense traffic (`38` & `44` vehicles), observation noise & dropout (`(0.03, 5%)`, `(0.06, 15%)`), unseen sudden-braking OOD disturbance (`p=0.08`), and style-cue strength `alpha in {0.0, 0.5, 1.0}`.
- **E6 (RQ5 Safety-Layer Attribution, Eval Only)**: `{none, rule_ttc, imag_filter}` × `{safe_dreamer, recurrent_ppo_lag, ppo, keep_lane}` across `{std, aggr70, dense40}` reporting `ego_fault_rate`, `mean_speed`, and `intervention_rate`.
- **E7 (Scaffolded Warm-Start)**: `{0 (reused from E1), 5k expert warm-start (counted inside 150k total budget)}` + pure 5k Behavioral Cloning (`bc_5k`), each × 5 seeds.

---

## 4. Statistical Testing & Reporting Discipline
- Aggregate per-seed means first (unit of replication = training seed, `N = 5`), then compute cross-seed mean, **95% stratified bootstrap CI**, and **IQM** (interquartile mean) for return metrics.
- Primary planned pairwise comparisons (`safe_dreamer` vs `recurrent_ppo_lag`, `safe_dreamer` vs `dreamer_wo_lag`, `ppo_lag` vs `ppo`, `recurrent_ppo_lag` vs `recurrent_ppo`) use **Welch's t-test** + bootstrap difference 95% CI with **Holm-Bonferroni correction**.
- The word **"显著" (statistically significant)** may ONLY be used when Holm-corrected `p < 0.05`. All negative or null results MUST be reported transparently.

---

## 5. Pre-Registered Hypotheses (H1–H5)
- **H1 (Sample Efficiency & Safety)**: At `50k` real environment steps, `Safe-Interactive Dreamer` achieves lower `ego_fault_rate` than `RecurrentPPO-Lag` (or reaches the target performance threshold in fewer environment steps).
- **H2 (2×2 Factorized Safety Effect)**: Adding PID-Lagrangian constraints reduces `ego_fault_rate` in BOTH model-based (`Safe-Interactive Dreamer` vs `Dreamer w/o Lag`) and model-free (`PPO-Lag` vs `PPO`, `RecurrentPPO-Lag` vs `RecurrentPPO`) frameworks under the identical budget `d = 0.040`.
- **H3 (Latent Style Inference)**: Linear probes on trained RSSM features outperform single-frame observations in predicting hidden NPC driving style, improve with slot observation duration (`age`), and yield an inference gap `>= 30%` relative to the oracle bound.
- **H4 (Imagination Horizon vs Model Bias)**: Closed-loop performance exhibits non-monotonic dependence on imagination horizon `H in {3, 5, 10, 15, 25}`, with degradation at large `H` coinciding with open-loop rollout error growth.
- **H5 (Safety-Layer Attribution)**: Analytical `RuleTTCShield` reduces collision rate across all tested policies (including `KeepLane`), while incurring lower intervention rate on `Safe-Interactive Dreamer` than on unconstrained `PPO`.
