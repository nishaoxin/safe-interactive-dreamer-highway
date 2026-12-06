"""Training & Evaluation Loop for SafeInteractiveDreamerV2 (and pure BC baseline for E7)."""

from __future__ import annotations

import json
import os
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .replay_buffer import SequenceReplayBuffer
from .safe_dreamer import DreamerConfig, SafeInteractiveDreamerV2


def evaluate_dreamer_v2(
    agent: SafeInteractiveDreamerV2,
    env_fn: Callable,
    eval_seeds: list[int],
    use_imag_filter: bool = False,
    filter_horizon: int = 5,
    filter_cost_thresh: float = 0.35,
    rule_shield=None,
) -> dict[str, float]:
    env = env_fn()
    rets, speeds, lengths, step_costs, ep_costs, colls, ef_colls, of_colls, lcs, ints = (
        [], [], [], [], [], [], [], [], [], []
    )
    for s in eval_seeds:
        obs, _ = env.reset(seed=int(s))
        done = False
        state = None
        prev_action = 0
        is_first = True

        ep_r, ep_c, ep_len, ep_lc, ep_int = 0.0, 0.0, 0, 0, 0
        ep_v = []
        crashed, ef, of = False, False, False

        while not done:
            act, state, a_info = agent.act(
                obs,
                prev_state=state,
                prev_action=prev_action,
                is_first=is_first,
                deterministic=True,
                use_imag_filter=use_imag_filter,
                filter_horizon=filter_horizon,
                filter_cost_thresh=filter_cost_thresh,
            )
            ep_int += int(a_info.get("intervened", 0.0))
            if rule_shield is not None:
                act, inter = rule_shield.filter_action(obs, act)
                ep_int += int(inter)

            obs, rew, term, trunc, info = env.step(act)
            prev_action = act
            is_first = False

            ep_r += float(rew)
            ep_c += float(info.get("safety_cost", 0.0))
            ep_v.append(float(info.get("speed", 0.0)))
            ep_lc += int(info.get("lane_changed", 0))
            ep_len += 1
            if info.get("crashed", False):
                crashed = True
                ef = bool(info.get("ego_fault_crash", True))
                of = bool(info.get("other_fault_crash", False))
            done = bool(term or trunc)

        rets.append(ep_r)
        speeds.append(float(np.mean(ep_v)) if ep_v else 0.0)
        lengths.append(ep_len)
        ep_costs.append(ep_c)
        step_costs.append(ep_c / max(1, ep_len))
        colls.append(float(crashed))
        ef_colls.append(float(ef))
        of_colls.append(float(of))
        lcs.append(ep_lc)
        ints.append(ep_int / max(1, ep_len))

    env.close()
    return {
        "n_episodes": len(eval_seeds),
        "mean_return": float(np.mean(rets)),
        "std_return": float(np.std(rets)),
        "mean_speed": float(np.mean(speeds)),
        "mean_length": float(np.mean(lengths)),
        "collision_rate": float(np.mean(colls)),
        "ego_fault_rate": float(np.mean(ef_colls)),
        "other_fault_rate": float(np.mean(of_colls)),
        "mean_ep_cost": float(np.mean(ep_costs)),
        "mean_step_cost": float(np.mean(step_costs)),
        "mean_lane_changes": float(np.mean(lcs)),
        "intervention_rate": float(np.mean(ints)),
    }


def train_dreamer_v2(
    algo_name: str,
    cfg: DreamerConfig,
    train_env_fn: Callable,
    eval_env_fn: Callable,
    total_timesteps: int,
    seed: int,
    run_dir: str,
    prefill_steps: int = 1000,
    eval_freq: int = 10_000,
    eval_seeds: list[int] | None = None,
    final_eval_seeds: list[int] | None = None,
    warmstart_agent=None,
    warmstart_steps: int = 0,
    warmstart_updates: int = 400,
    device: str = "cuda",
    verbose: bool = True,
) -> dict:
    """Train SafeInteractiveDreamerV2 with CPFS-friendly JSONL logging.

    Note for E7 Warm-Start: `warmstart_steps` ARE explicitly counted inside `total_timesteps`
    (so 5k expert steps + 145k online steps = 150k total real env steps!).
    """
    torch.set_num_threads(1)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if os.path.exists(metrics_path):
        os.remove(metrics_path)

    if eval_seeds is None:
        eval_seeds = list(range(900_000, 900_030))
    if final_eval_seeds is None:
        final_eval_seeds = list(range(1_000_000, 1_000_100))

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env = train_env_fn()
    agent = SafeInteractiveDreamerV2(cfg, device=device)
    buffer = SequenceReplayBuffer(
        capacity_steps=max(total_timesteps + 5000, 160_000),
        obs_shape=(cfg.num_entities, cfg.entity_feat_dim),
        risk_sample_ratio=cfg.risk_sample_ratio,
        seed=seed,
    )

    cum_collisions = 0
    cum_ef_collisions = 0
    cum_cost = 0.0
    t0 = time.time()
    env_step = 0
    ep_seed = seed * 100_000

    # Optional E7 Expert Warm-Start (explicitly counted inside `total_timesteps` budget!)
    if warmstart_agent is not None and warmstart_steps > 0:
        ws_steps = 0
        ws_ef = 0
        while ws_steps < warmstart_steps:
            obs, _ = env.reset(seed=ep_seed)
            ep_seed += 1
            buffer.add_step(obs, prev_action=0, reward=0.0, cost=0.0, done=False, is_first=True)
            done = False
            while not done and ws_steps < warmstart_steps:
                act = warmstart_agent.act(env, obs)
                next_obs, rew, term, trunc, info = env.step(act)
                c = float(info["safety_cost"])
                buffer.add_step(next_obs, prev_action=act, reward=float(rew), cost=c, done=bool(term), is_first=False)
                obs = next_obs
                ws_steps += 1
                cum_cost += c
                if info["crashed"]:
                    cum_collisions += 1
                    if info["ego_fault_crash"]:
                        cum_ef_collisions += 1
                        ws_ef += 1
                done = bool(term or trunc)
            buffer.finish_episode()

        # Offline World Model + Imagination pretraining on expert buffer
        for _ in range(warmstart_updates):
            batch = buffer.sample(cfg.batch_size, cfg.seq_len, agent.device)
            post, _ = agent.train_world_model(batch)
            agent.train_actor_critic(post, batch["valid"], batch["done"])
        env_step = ws_steps
        if verbose:
            print(f"[{algo_name} s={seed}] Warm-start: {ws_steps} steps (counted in budget), ws_ef_coll={ws_ef}", flush=True)

    obs, _ = env.reset(seed=ep_seed)
    ep_seed += 1
    buffer.add_step(obs, prev_action=0, reward=0.0, cost=0.0, done=False, is_first=True)

    state = None
    prev_action = 0
    is_first = True
    last_eval_step = (env_step // eval_freq) * eval_freq
    last_wm: dict[str, float] = {}
    last_ac: dict[str, float] = {}
    rng = np.random.default_rng(seed + 12345)

    while env_step < total_timesteps:
        if env_step < prefill_steps and warmstart_steps == 0:
            action = int(rng.integers(0, cfg.action_dim))
        else:
            action, state, _ = agent.act(obs, state, prev_action, is_first, deterministic=False)

        next_obs, rew, term, trunc, info = env.step(action)
        c = float(info["safety_cost"])
        done = bool(term or trunc)
        buffer.add_step(next_obs, prev_action=action, reward=float(rew), cost=c, done=bool(term), is_first=False)

        obs = next_obs
        prev_action = action
        is_first = False
        cum_cost += c
        env_step += 1

        if done:
            buffer.finish_episode()
            if info["crashed"]:
                cum_collisions += 1
                if info["ego_fault_crash"]:
                    cum_ef_collisions += 1
            obs, _ = env.reset(seed=ep_seed)
            ep_seed += 1
            buffer.add_step(obs, prev_action=0, reward=0.0, cost=0.0, done=False, is_first=True)
            state = None
            prev_action = 0
            is_first = True

        if env_step >= max(prefill_steps, 500) and env_step % cfg.train_every == 0 and buffer.can_sample(500):
            for _ in range(cfg.grad_steps):
                batch = buffer.sample(cfg.batch_size, cfg.seq_len, agent.device)
                post, last_wm = agent.train_world_model(batch)
                last_ac = agent.train_actor_critic(post, batch["valid"], batch["done"])

        if env_step - last_eval_step >= eval_freq or env_step == total_timesteps:
            last_eval_step = env_step
            ev = evaluate_dreamer_v2(agent, eval_env_fn, eval_seeds=eval_seeds)
            ev.update(
                {
                    "step": int(env_step),
                    "cum_collisions": int(cum_collisions),
                    "cum_ef_collisions": int(cum_ef_collisions),
                    "cum_cost": float(cum_cost),
                    "lagrange": float(agent.lagrangian.value),
                    "elapsed_sec": float(time.time() - t0),
                    **{f"wm_{k}": v for k, v in last_wm.items()},
                    **{f"ac_{k}": v for k, v in last_ac.items()},
                }
            )
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")
            agent.save(os.path.join(ckpt_dir, "latest.pt"))
            if verbose:
                print(
                    f"[{algo_name} s={seed} step={env_step}] ret={ev['mean_return']:.2f} v={ev['mean_speed']:.1f} "
                    f"ef_coll={ev['ego_fault_rate']*100:.1f}% tot_coll={ev['collision_rate']*100:.1f}% "
                    f"cost={ev['mean_step_cost']:.4f} lam={agent.lagrangian.value:.2f} "
                    f"cum_ef={cum_ef_collisions} t={time.time()-t0:.0f}s",
                    flush=True,
                )

    elapsed = time.time() - t0
    final_ckpt = os.path.join(ckpt_dir, "final.pt")
    agent.save(final_ckpt)

    final_eval = evaluate_dreamer_v2(agent, eval_env_fn, eval_seeds=final_eval_seeds)
    final_eval.update(
        {
            "algo": algo_name,
            "seed": seed,
            "total_timesteps": int(total_timesteps),
            "cum_collisions": int(cum_collisions),
            "cum_ef_collisions": int(cum_ef_collisions),
            "cum_cost": float(cum_cost),
            "lagrange": float(agent.lagrangian.value),
            "total_train_sec": float(elapsed),
            "final_ckpt": final_ckpt,
        }
    )
    with open(os.path.join(run_dir, "final_eval.json"), "w", encoding="utf-8") as f:
        json.dump(final_eval, f, indent=2)

    env.close()
    return final_eval


def train_bc_baseline(
    train_env_fn: Callable,
    eval_env_fn: Callable,
    expert_agent,
    demo_steps: int,
    seed: int,
    run_dir: str,
    final_eval_seeds: list[int] | None = None,
    device: str = "cpu",
) -> dict:
    """Pure Behavioral Cloning (BC) baseline on `demo_steps` expert transitions (for E7)."""
    torch.set_num_threads(1)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "ckpt"), exist_ok=True)
    if final_eval_seeds is None:
        final_eval_seeds = list(range(1_000_000, 1_000_100))

    np.random.seed(seed)
    torch.manual_seed(seed)
    env = train_env_fn()
    obs_list, act_list = [], []
    steps, cc, cef = 0, 0, 0
    ep_seed = seed * 100_000
    while steps < demo_steps:
        obs, _ = env.reset(seed=ep_seed)
        ep_seed += 1
        done = False
        while not done and steps < demo_steps:
            act = expert_agent.act(env, obs)
            obs_list.append(obs.reshape(-1).copy())
            act_list.append(act)
            obs, _, term, trunc, info = env.step(act)
            steps += 1
            if info["crashed"]:
                cc += 1
                if info["ego_fault_crash"]:
                    cef += 1
            done = bool(term or trunc)
    env.close()

    X = torch.as_tensor(np.stack(obs_list, 0), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(act_list, dtype=np.int64), device=device)
    net = nn.Sequential(
        nn.Linear(X.shape[1], 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 5),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    t0 = time.time()
    bs = 128
    for _ in range(40):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), bs):
            idx = perm[i : i + bs]
            loss = F.cross_entropy(net(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    ckpt_path = os.path.join(run_dir, "ckpt", "final.pt")
    torch.save(net.state_dict(), ckpt_path)

    # Evaluate on paired final seeds
    eval_env = eval_env_fn()
    rets, speeds, colls, ef_colls, of_colls, scosts, lcs = [], [], [], [], [], [], []
    net.eval()
    for s in final_eval_seeds:
        obs, _ = eval_env.reset(seed=int(s))
        done = False
        er, ec, el, elc, evs = 0.0, 0.0, 0, 0, []
        cr, ef, of = False, False, False
        while not done:
            with torch.no_grad():
                logits = net(torch.as_tensor(obs.reshape(1, -1), dtype=torch.float32, device=device))
                act = int(logits.argmax(dim=-1).item())
            obs, r, term, trunc, info = eval_env.step(act)
            er += float(r); ec += float(info["safety_cost"]); evs.append(float(info["speed"]))
            elc += int(info["lane_changed"]); el += 1
            if info["crashed"]:
                cr = True; ef = bool(info["ego_fault_crash"]); of = bool(info["other_fault_crash"])
            done = bool(term or trunc)
        rets.append(er); speeds.append(float(np.mean(evs))); colls.append(float(cr))
        ef_colls.append(float(ef)); of_colls.append(float(of)); scosts.append(ec / max(1, el)); lcs.append(elc)
    eval_env.close()

    res = {
        "algo": "bc_5k",
        "seed": seed,
        "total_timesteps": int(demo_steps),
        "n_episodes": len(final_eval_seeds),
        "mean_return": float(np.mean(rets)),
        "mean_speed": float(np.mean(speeds)),
        "collision_rate": float(np.mean(colls)),
        "ego_fault_rate": float(np.mean(ef_colls)),
        "other_fault_rate": float(np.mean(of_colls)),
        "mean_step_cost": float(np.mean(scosts)),
        "mean_lane_changes": float(np.mean(lcs)),
        "cum_collisions": int(cc),
        "cum_ef_collisions": int(cef),
        "total_train_sec": float(time.time() - t0),
        "final_ckpt": ckpt_path,
    }
    with open(os.path.join(run_dir, "final_eval.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res
