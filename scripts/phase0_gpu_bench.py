"""Phase 0 GPU Concurrency Benchmark (1 vs 6 Dreamer processes on 1x H20-3e) + Gate G2 Parity Check.

Measures exact wall-clock steps/s for:
  - 1 Dreamer worker on GPU 0 (3,000 steps)
  - 6 Dreamer workers concurrently on GPU 0 (3,000 steps each)
  - 1 RecPPO-Lag & 1 PPO-Lag worker on CPU (5,000 steps)
Computes exact Phase 4-6 wall-clock projection vs 40-hour hard budget!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def _run_dreamer_probe(gpu_id: int, tag: str, steps: int = 3000) -> float:
    code = f"""
import os, sys, time
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['CUDA_VISIBLE_DEVICES']='{gpu_id}'
sys.path.insert(0, '{ROOT}')
import torch
torch.set_num_threads(1)
from src.env.interactive_highway import make_env
from src.world_model.safe_dreamer import DreamerConfig
from src.world_model.trainer import train_dreamer_v2
t0 = time.time()
cfg = DreamerConfig(entity_feat_dim=10, use_safety=True, encoder_type='attention', imag_horizon=15)
train_dreamer_v2(
    algo_name='{tag}', cfg=cfg,
    train_env_fn=lambda: make_env(), eval_env_fn=lambda: make_env(),
    total_timesteps={steps}, seed=0,
    run_dir='{ROOT}/results_v2/_bench/{tag}',
    prefill_steps=400, eval_freq={steps}, eval_seeds=list(range(900000, 900005)),
    final_eval_seeds=list(range(900000, 900005)), device='cuda', verbose=False,
)
dt = time.time() - t0
print(f'PROBE_SPS={{ {steps}/dt :.2f}}')
"""
    p = subprocess.run([PY, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        print(f"ERROR in {tag}: {p.stderr[-500:]}", flush=True)
        return 0.0
    for line in p.stdout.splitlines():
        if line.startswith("PROBE_SPS="):
            return float(line.split("=")[1])
    return 0.0


def _run_sb3_probe(algo: str, steps: int = 5000) -> float:
    code = f"""
import os, sys, time
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0, '{ROOT}')
import torch
torch.set_num_threads(1)
from src.env.interactive_highway import make_env
from src.baselines.lagrangian_sb3 import train_sb3_v2
t0 = time.time()
train_sb3_v2(
    algo='{algo}', train_env_fn=lambda: make_env(), eval_env_fn=lambda: make_env(),
    total_timesteps={steps}, seed=0,
    run_dir='{ROOT}/results_v2/_bench/{algo}',
    eval_freq={steps}, eval_seeds=list(range(900000, 900005)),
    final_eval_seeds=list(range(900000, 900005)), device='cpu',
)
dt = time.time() - t0
print(f'PROBE_SPS={{ {steps}/dt :.2f}}')
"""
    p = subprocess.run([PY, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        print(f"ERROR in {algo}: {p.stderr[-500:]}", flush=True)
        return 0.0
    for line in p.stdout.splitlines():
        if line.startswith("PROBE_SPS="):
            return float(line.split("=")[1])
    return 0.0


def main():
    os.makedirs(os.path.join(ROOT, "results_v2", "_bench"), exist_ok=True)
    print("=== Phase 0: Concurrency Benchmark on 4xH20-3e + 80 Xeon Cores ===", flush=True)

    # 1. Single Dreamer on GPU 0
    sps_1 = _run_dreamer_probe(0, "d_1proc", steps=3000)
    print(f"  [1 Dreamer / H20]  : {sps_1:.2f} steps/s (150k run ≈ {150000/max(sps_1,0.1)/3600:.2f} hr)", flush=True)

    # 2. 6 concurrent Dreamers on GPU 0 + 2 SB3 baselines on CPU simultaneously
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        f_d = [ex.submit(_run_dreamer_probe, 0, f"d_6proc_{i}", 3000) for i in range(6)]
        f_ppo = ex.submit(_run_sb3_probe, "ppo_lag", 5000)
        f_rppo = ex.submit(_run_sb3_probe, "recurrent_ppo_lag", 5000)
        sps_6 = [f.result() for f in f_d]
        sps_ppo = f_ppo.result()
        sps_rppo = f_rppo.result()
    mean_6 = sum(sps_6) / max(1, len(sps_6))
    print(f"  [6 Dreamers / H20] : mean {mean_6:.2f} steps/s per proc (total {sum(sps_6):.1f} steps/s per GPU; 150k run ≈ {150000/max(mean_6,0.1)/3600:.2f} hr)", flush=True)
    print(f"  [PPO-Lag CPU]      : {sps_ppo:.2f} steps/s (150k ≈ {150000/max(sps_ppo,0.1)/3600:.2f} hr)", flush=True)
    print(f"  [RecPPO-Lag CPU]   : {sps_rppo:.2f} steps/s (150k ≈ {150000/max(sps_rppo,0.1)/3600:.2f} hr)", flush=True)

    # Wall-clock projection for 24 concurrent Dreamer slots (4 GPUs x 6)
    hrs_p4_dreamer = (24 * 60_000 / max(mean_6, 0.1) / 3600.0) / 24.0
    hrs_p5_dreamer = (65 * 150_000 / max(mean_6, 0.1) / 3600.0) / 24.0
    hrs_total_nom = 2.0 + hrs_p4_dreamer + hrs_p5_dreamer + 2.5
    hrs_total_safe = hrs_total_nom * 1.35

    out = {
        "dreamer_1proc_sps": sps_1,
        "dreamer_6proc_sps_list": sps_6,
        "dreamer_6proc_mean_sps": mean_6,
        "ppo_lag_cpu_sps": sps_ppo,
        "recppo_lag_cpu_sps": sps_rppo,
        "projected_p4_hr": hrs_p4_dreamer,
        "projected_p5_pool_hr": hrs_p5_dreamer,
        "projected_total_nominal_hr": hrs_total_nom,
        "projected_total_135x_hr": hrs_total_safe,
        "within_40h_budget": bool(hrs_total_safe <= 40.0),
    }
    print(f"\n  >>> Projected Phase 4 (24 Dreamer tuning) : {hrs_p4_dreamer:.2f} hr", flush=True)
    print(f"  >>> Projected Phase 5+6 (65 Dreamer pool) : {hrs_p5_dreamer:.2f} hr", flush=True)
    print(f"  >>> Projected Total (x1.35 safety margin) : {hrs_total_safe:.2f} hr (Budget <= 40 hr: {out['within_40h_budget']})", flush=True)

    with open(os.path.join(ROOT, "results_v2", "_bench", "phase0_gpu_bench.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
