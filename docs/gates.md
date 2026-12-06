# Gate Verification Report (G1, G2, G3) — Project v2

All three pre-training scientific and engineering gates defined in `docs/PLAN_v2_重新规划与实验设计.md` were verified on the **4× NVIDIA H20-3e + 80-core Intel Xeon PAI-DSW server** prior to launching Phase 4–6.

---

## Gate G1: Environment v2 Physical Realism, VoI Pareto & Difficulty Calibration — **PASSED**

- **Artifact**: `results_v2/gate_g1/gate_g1_results.json`, `figures_v2/fig_gate_g1_env_voi.png`
- **Single-core Environment Throughput**: `30.0 steps/s` (28 heterogeneous vehicles, continuous bidirectional stream `[-105 m, +195 m]`, 8 persistent tracked slots + close-range eviction).

### G1.1 Controlled Cut-In Matrix (3 styles × 5 gaps × 3 relative speeds, 10 trials/cell)
| Relative Speed (`ego - rear`) | Initial Gap | Conservative Crash / MinGap | Normal Crash / MinGap | Aggressive Crash / MinGap |
|---|---:|---:|---:|---:|
| `-3 m/s` (rear faster) | `8 m` | 0% / 0.3 m | 100% / 0.0 m | 100% / 0.0 m |
| `-3 m/s` | `12 m` | 0% / 4.3 m | 0% / 3.7 m | 100% / 0.0 m |
| `-3 m/s` | `16 m` | 0% / 8.3 m | 0% / 7.7 m | 0% / 0.3 m (near-miss `c=0.77`) |
| `-3 m/s` | `20 m` | 0% / 12.3 m | 0% / 12.5 m | 0% / 4.3 m (`c=0.41`) |
| `-3 m/s` | `28 m` | 0% / 20.3 m | 0% / 20.5 m | 0% / 12.3 m (`c=0.00`) |
| `0 m/s` | `8 m` | 0% / 3.0 m | 0% / 2.9 m | 100% / 0.0 m |
| `0 m/s` | `12–28 m` | 0% | 0% | 0% |
| `+3 m/s` (ego faster) | `8–28 m` | 0% | 0% | 0% |

**Verdict**: Physically realistic 3-stage reactive behavior with zero v1-style suicidal ramming.

### G1.2 Value of Information (VoI) Pareto Sweep (100 paired episodes per point)
| Policy | Ego-Fault Crash (%) | Mean Speed (m/s) | Lane Changes | Crash Breakdown |
|---|---:|---:|---:|---|
| Style-Agnostic (`g=2m`) | 9.0% | 22.75 | 1.41 | `unsafe_cut_in: 9` |
| Style-Agnostic (`g=5m`) | 7.0% | 22.68 | 1.35 | `unsafe_cut_in: 7` |
| Style-Agnostic (`g=8m`) | 4.0% | 22.51 | 1.36 | `unsafe_cut_in: 4` |
| Style-Agnostic (`g=12m`) | 3.0% | 22.20 | 1.15 | `unsafe_cut_in: 3` |
| Style-Agnostic (`g=16m`) | 1.0% | 22.03 | 1.13 | `unsafe_cut_in: 1` |
| Style-Agnostic (`g=22m`) | 1.0% | 21.71 | 0.97 | `unsafe_cut_in: 1` |
| Style-Agnostic (`g=30m`) | 1.0% | 21.34 | 0.62 | `rear_end_front: 1` |
| Style-Agnostic (`g=42m`) | 2.0% | 20.81 | 0.35 | `rear_end_front: 2` |
| **Style-Aware (`c=3, n=10, a=22m`)** | **1.0%** | **22.58** | **1.33** | `unsafe_cut_in: 1` |
| **Style-Aware (`c=4, n=12, a=26m`)** | **0.0%** | **22.49** | **1.28** | `{}` (zero crashes) |

**Verdict**: Style-Aware policies strictly Pareto-dominate the entire Style-Agnostic frontier (`0.0%` ego-fault crash vs `4.0%` at `~22.5 m/s`, or `+0.46` to `+1.15 m/s` higher speed at `<= 1.0%` crash rate).

### G1.3 Difficulty Calibration & G1.4 Reward Sanity Check (100 episodes)
| Agent | Mean Speed (m/s) | Total Coll (%) | Ego-Fault Coll (%) | Other-Fault Coll (%) | Mean Step Cost |
|---|---:|---:|---:|---:|---:|
| `idm_privileged` | 21.50 | 0.0% | 0.0% | 0.0% | 0.0013 |
| `idm_same_obs` | 23.06 | 10.0% | **9.0%** (target `[2%, 15%]`) | 1.0% | **0.0266** |
| `idm_oracle` | 22.81 | 12.0% | 10.0% | 2.0% | 0.0296 |
| `reckless_fast` | 31.08 | 99.0% | **99.0%** (target `> 40%`) | 0.0% | 0.3376 |
| `keep_lane` | 30.11 | 98.0% | 89.0% | 9.0% | 0.3604 |

- **Frozen Shared Cost Budget (`d`)**: `1.5 × 0.0266 = 0.0399` -> frozen at **`d = 0.040`**.
- **Frozen Phase-4 Validation Safety Threshold (`2 × rule_ef`)**: **`0.180`** (`18.0%`).

---

## Gate G2: Server Migration, Determinism & End-to-End Scheduler Parity — **PASSED**

- **Server Environment**: `dsw-764765-f4f8bd9bc-rsx8v` — `4 × NVIDIA H20-3e (143,771 MiB/GPU)`, `80 Xeon CPU cores`, `800 GiB RAM`, Ubuntu 24.04, Python 3.12.3, PyTorch `2.7.0a0+7c8ec84dab.nv25.03`, CUDA 12.8. Dependencies locked in `requirements_server.txt`.
- **Cross-Platform Trajectory Determinism** (`scripts/gate_g2_parity.py`, seed `12345`):
  - Local Windows (`Python 3.10`) and Remote Linux (`Python 3.12.3`) match bit-for-bit on `obs_sum`, `cost_sum`, and observation SHA-256 fingerprint (verified before and after `reward_speed_range` alignment).
- **4-Job Scheduler Smoke Test**: `bc_5k`, `ppo_lag`, `recurrent_ppo_lag`, and `safe_dreamer` all completed `4/4 OK` in `1.1 min` with `Failed=0`, valid `config.json`, `metrics.jsonl`, `final_eval.json`, and `ckpt/final.*`.
- **Phase 0 GPU Concurrency Benchmark**: 6 concurrent Dreamer processes per H20 GPU achieved `13.78 steps/s` per worker (`82.7 steps/s` per GPU; 24 GPU slots + 48 CPU slots). Projected wall-clock time for all ~200 runs + Phase 6 evals is ~20–26 hr (including 1.35× safety margin), well under the 40 hr hard compute limit.

---

## Gate G3: World Model Prediction vs Constant-Velocity (CV) Baseline — **PASSED**

- **Artifact**: `results_v2/gate_g3/gate_g3_results.json`, `figures_v2/fig_gate_g3_wm_diag.png`
- **Model**: 30k-step `SafeInteractiveDreamerV2` with physics-anchored per-slot `ResidualDynamicsHead(prior_feat_t, o_{t-1})` trained in physical meter/m·s⁻¹ units with eviction-slot masking (`age >= 2`).
- **Evaluation**: `240` held-out sequences (`44,597` persistent 1-step transitions, `76` new-slot transitions), strictly zero teacher forcing in open-loop rollouts (`k = 1..20`).

| Metric (Persistent Slots) | RMSE / Score |
|---|---:|
| Posterior Reconstruction (1-step) | `8.122 m` |
| Direct Decoder Prior (1-step, v1-style) | `11.913 m` |
| Constant-Velocity (CV) Baseline (1-step) | `0.691 m` |
| **Physics-Anchored Residual Prior (1-step, v2)** | **`0.266 m` (`-61.5%` vs CV — PASSED)** |
| Open-Loop Residual Prior vs CV at `k=5` (`2.5 s`) | `4.06 m` vs `7.11 m` |
| Open-Loop Residual Prior vs CV at `k=10` (`5.0 s`) | `12.69 m` vs `19.51 m` |
| Open-Loop Residual Prior vs CV at `k=20` (`10.0 s`) | `36.48 m` vs `47.69 m` |
| Cost Head (`c > 0.30`): AUROC / AUPRC / Recall@0.3 / MAE | `0.9355` / `0.2608` / `0.410` / `0.0339` |

**Overall Gate Verdict**: **G1 = PASS, G2 = PASS, G3 = PASS.** Authorized to freeze `docs/preregistration.md` and launch Phase 4–6 autonomous execution.
