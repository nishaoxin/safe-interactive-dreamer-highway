# Engineering & Scientific Decisions Log (PLAN v2)

This document records all concrete design, calibration, and infrastructure decisions taken during the v2 upgrade relative to `docs/PLAN_v2_重新规划与实验设计.md`.

## D1. Persistent Observation Slot Capacity & Close-Range Eviction
- **Issue found during Gate G1**: With v1's 6 persistent slots (`num_tracked_npcs = 6`) and no close-range eviction, distant vehicles occupying slots occasionally prevented newly approaching nearby vehicles from entering the observation tensor, causing `IDMMOBILSameObsAgent` to suffer ~26% ego-fault collisions (vs 5% for privileged `IDM+MOBIL`).
- **Decision**: Upgrade tracked NPC slots from 6 to **8 persistent slots** (`obs.shape = (9, 10)` for `persistent`/`distance_sorted`, `(9, 13)` for `oracle`) and add a **critical close-range eviction rule** (`|dx| < 30 m, |dy| <= 5 m`) that replaces only the farthest tracked non-critical vehicle when all 8 slots are full.
- **Verification**: Eliminated same-obs blind spots while maintaining long slot persistence (31k+ persistent transitions vs < 400 new-slot transitions per 240 episodes in Gate G3).

## D2. Realistic 3-Stage Reactive Physics & Safe NPC-vs-NPC Flow
- **Issue found during Gate G1**:
  1. `DiscreteMetaAction` originally had a minimum `target_speed` of `18.0 m/s`, which forced ego to rear-end slower (`15–17 m/s`) congested traffic even while issuing `ACTION_SLOWER`.
  2. Standard `highway-env` `Vehicle.create_random` spawned all NPCs ahead of ego; fast aggressive vehicles (`28–32 m/s`) immediately pulled away ahead of ego and rarely approached from behind during lane changes.
  3. Unconstrained NPC-vs-NPC MOBIL lane changes caused NPCs to cut into aggressive NPCs with reaction delay, creating stopped dead-wreck pileups (`0.2 m/s`) across lanes.
- **Decision**:
  1. Expand `target_speeds` to `[12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 34.0]` (same 5 discrete actions: `LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER`).
  2. Spawn 28 heterogeneous NPCs across a continuous bidirectional highway stream spanning `[ego_x - 105 m, ego_x + 195 m]` (45% rear, 55% front) with guaranteed same-lane launch separation (`>= 17 m`, `>= 22 m` around ego).
  3. Add a physical clearance guard inside `InteractiveVehicle.mobil()` (`front >= 24 m`, `rear >= 28 m`) so NPC-vs-NPC pileups do not contaminate episodes, while keeping the 3-stage reactive merge physics (`Stage A` gap closing `a <= +3.0 m/s^2`, `Stage B` emergency braking down to `-6.8 m/s^2` with `p_late = 0.75` human gas-to-brake delay `0.9 s`, `Stage C` abort) 100% uniform across all mergers (zero `is_ego` special casing).
- **Verification**: Passed all 4 Gate G1 sub-checks (physically realistic cut-in matrix with 0% conservative crash and zero suicidal ramming; clear Style-Aware VoI Pareto dominance `0.0%` ego-fault at `22.49 m/s` vs `4.0%` for Style-Agnostic at `22.51 m/s`; `idm_same_obs` `ego_fault = 9.0%` inside `[2%, 15%]`; `reckless_fast` `ego_fault = 99.0%`, return `-1.28 << 19.52`).

## D3. Physics-Anchored Per-Slot Residual World Model (Gate G3)
- **Diagnosis from first Gate G3 run**: Direct latent reconstruction had `19.54 m` RMSE (dominated by small squared magnitude of `dx/100` relative to classification losses), and a global-only residual head trained on unfiltered eviction transitions missed the Constant-Velocity (CV) baseline by `0.032 m` (`1.564 m` vs `1.532 m`), while the Cost Head already achieved `AUROC = 0.9755`, `Recall@0.3 = 0.742`.
- **Decision**:
  1. Upgrade `ResidualDynamicsHead` to a per-entity residual predictor conditioned on `(prior_feat_t, o_{t-1})` (using the model's OWN predicted `o_hat_{t-1}` during open-loop rollout — strictly zero teacher forcing).
  2. Compute residual loss directly in physical meters / m/s units (`dx_m`, `dy_m`, `dvx`, `dvy`) and mask out newly-evicted slots (`age == 1`, `age_norm < 0.08`) during training.
  3. Re-weight `ObsDecoder` kinematic dimensions (`dx: 40, dy: 16, dvx: 6, dvy: 4`) to match physical meters.

## D4. Remote 4×H20-3e Server Execution & Detached Process Management
- **Infrastructure check**: The `4 x NVIDIA H20-3e (143 GB)` container (80 Xeon cores, 800 GB RAM) does not have `tmux` or `screen` installed.
- **Decision**: Use `setsid nohup ... </dev/null >logs/master_v2_*.log 2>&1 &` inside `scripts/launch_remote_v2.sh` with PID tracking (`logs/master_v2.pid`) and live monitoring via `scripts/check_remote_v2.sh`.
- **Concurrency & Thread Hygiene**: Benchmarked 6 concurrent Dreamer processes per H20 GPU (`13.78 steps/s` per worker, `82.7 steps/s` per GPU; 24 GPU slots + 48 CPU slots total) with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and `torch.set_num_threads(1)` enforced in every worker. Projected total wall-clock time for all ~200 runs (including Phase 4 tuning, 150k main/ablations/horizon/warmstart, 500k model-free continuations, and Phase 6 evaluation suite) is ~21–26 hr, comfortably within the 40 hr hard compute budget without cropping any experiment.

## D5. SB3 Continuation Step-Counter Fix & Speed-Reward Alignment
- **Bug caught during pre-launch code audit**: When continuing SB3 models from 150k to 500k (`reset_num_timesteps=False`), `self.num_timesteps` already starts at `150_000`. Adding `step_offset` in `SB3V2Callback` would have double-counted steps on continuation logs. Fixed to use `global_step = int(self.num_timesteps)` directly while initializing `self.last_eval_step = step_offset`.
- **Speed-reward range alignment**: Aligned `reward_speed_range` to `[12.0, 34.0]` to match the expanded `target_speeds = [12, 16, 20, 24, 28, 32, 34]`, removing the zero-reward plateau between 12 and 18 m/s while preserving identical trajectories, collisions, costs, and G1.4 reward sanity (`reckless_fast` return << `idm_same_obs` return).
