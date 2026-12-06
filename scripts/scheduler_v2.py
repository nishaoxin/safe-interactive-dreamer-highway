"""Dual-pool (GPU + CPU) LPT resumable job scheduler for 4x H20-3e + 80 Xeon cores.

Features (PLAN_v2 Section 8.4):
- Separate GPU pool (`num_gpus * slots_per_gpu`, default 4 * 6 = 24) and CPU pool (`cpu_slots`, default 48)
- Longest-Processing-Time (LPT) priority ordering via `est_cost` so long runs start immediately
- Automatic dependency support (`depends_on` path check for 150k -> 500k continuation runs)
- Auto-skips completed runs (`final_eval.json` exists), auto-retries failed runs once
- Locks OMP/MKL/OPENBLAS threads to 1 in every spawned worker
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
WORKER = os.path.join(ROOT, "scripts", "run_single_v2.py")


def run_job_pool(
    jobs: list[dict],
    num_gpus: int = 4,
    slots_per_gpu: int = 6,
    cpu_slots: int = 48,
    job_spec_dir: str | None = None,
    max_retries: int = 1,
) -> list[dict]:
    """Execute a heterogeneous pool of GPU and CPU jobs concurrently with LPT scheduling."""
    if job_spec_dir is None:
        job_spec_dir = os.path.join(ROOT, "jobs", f"pool_{int(time.time())}")
    os.makedirs(job_spec_dir, exist_ok=True)

    # Filter already-done jobs immediately
    pending = []
    skipped = 0
    for j in jobs:
        if os.path.exists(os.path.join(j["run_dir"], "final_eval.json")):
            skipped += 1
        else:
            pending.append(dict(j))

    # Sort descending by estimated duration (LPT scheduling)
    pending.sort(key=lambda x: float(x.get("est_cost", 1.0)), reverse=True)
    print(
        f"[SCHEDULER] Total={len(jobs)} | Skipped={skipped} | Pending={len(pending)} | "
        f"GPU_slots={num_gpus*slots_per_gpu} ({num_gpus}x{slots_per_gpu}) | CPU_slots={cpu_slots}",
        flush=True,
    )
    if not pending:
        return []

    gpu_pool = queue.Queue()
    for _ in range(slots_per_gpu):
        for g in range(num_gpus):
            gpu_pool.put(g)

    cpu_sem = threading.Semaphore(cpu_slots)
    lock = threading.Lock()
    active_threads: list[threading.Thread] = []
    failed_jobs: list[dict] = []
    completed_count = 0
    t_start = time.time()

    def _exec_one(job: dict, gpu_id: int | None):
        nonlocal completed_count
        tag = job.get("name", f"{job['algo']}_s{job['seed']}")
        run_dir = job["run_dir"]
        os.makedirs(run_dir, exist_ok=True)
        spec_path = os.path.join(job_spec_dir, f"{tag.replace('/', '_')}_{id(job)}.json")
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(job, f, indent=2)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""

        log_path = os.path.join(run_dir, "stdout.log")
        rc = -1
        t0 = time.time()
        try:
            for attempt in range(max_retries + 1):
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(f"\n=== START attempt={attempt} gpu={gpu_id} time={time.strftime('%F %T')} ===\n")
                    lf.flush()
                    proc = subprocess.run(
                        [PY, "-u", WORKER, "--job-json", spec_path],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                    rc = proc.returncode
                if rc == 0 and os.path.exists(os.path.join(run_dir, "final_eval.json")):
                    break
                time.sleep(2.0)
        finally:
            if gpu_id is not None:
                gpu_pool.put(gpu_id)
            else:
                cpu_sem.release()

        dt = (time.time() - t0) / 60.0
        with lock:
            completed_count += 1
            if rc != 0:
                failed_jobs.append({"tag": tag, "rc": rc, "log": log_path})
            print(
                f"[SCHEDULER {completed_count}/{len(pending)} | {(time.time()-t_start)/60:.1f}m] "
                f"{'OK' if rc==0 else f'FAIL(rc={rc})'} {tag} (gpu={gpu_id}, {dt:.1f}m)",
                flush=True,
            )

    # Dispatch loop supporting optional `depends_on` (e.g., 500k continuation waits for 150k final_eval.json)
    remaining = list(pending)
    while remaining:
        dispatched_any = False
        next_remaining = []
        for job in remaining:
            dep = job.get("depends_on")
            if dep and not os.path.exists(dep):
                next_remaining.append(job)
                continue

            res_type = job.get("resource", "gpu" if job["algo"].startswith(("dreamer", "safe_dreamer")) else "cpu")
            if res_type == "gpu":
                try:
                    gid = gpu_pool.get(block=False)
                except queue.Empty:
                    next_remaining.append(job)
                    continue
                th = threading.Thread(target=_exec_one, args=(job, gid), daemon=False)
                th.start()
                active_threads.append(th)
                dispatched_any = True
            else:
                if not cpu_sem.acquire(blocking=False):
                    next_remaining.append(job)
                    continue
                th = threading.Thread(target=_exec_one, args=(job, None), daemon=False)
                th.start()
                active_threads.append(th)
                dispatched_any = True

        remaining = next_remaining
        if remaining and not dispatched_any:
            time.sleep(2.0)

    for th in active_threads:
        th.join()

    print(
        f"[SCHEDULER DONE] Finished {len(pending)} jobs in {(time.time()-t_start)/60:.1f} min | Failed={len(failed_jobs)}",
        flush=True,
    )
    return failed_jobs
