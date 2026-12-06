"""Sequence replay buffer v2 with configurable risk-prioritized sampling (0.0 for E3 ablation)."""

from __future__ import annotations

import numpy as np
import torch


class SequenceReplayBuffer:
    def __init__(
        self,
        capacity_steps: int = 200_000,
        obs_shape: tuple[int, ...] = (9, 10),
        risk_sample_ratio: float = 0.35,
        risk_threshold: float = 0.25,
        seed: int = 0,
    ):
        self.capacity_steps = capacity_steps
        self.obs_shape = obs_shape
        self.risk_sample_ratio = float(risk_sample_ratio)
        self.risk_threshold = float(risk_threshold)
        self.rng = np.random.default_rng(seed)

        self.episodes: list[dict[str, np.ndarray]] = []
        self.risky_indices: list[tuple[int, int]] = []
        self.total_steps = 0
        self._reset_current()

    def _reset_current(self) -> None:
        self._cur_obs: list[np.ndarray] = []
        self._cur_act: list[int] = []
        self._cur_rew: list[float] = []
        self._cur_cost: list[float] = []
        self._cur_done: list[bool] = []
        self._cur_is_first: list[bool] = []

    def add_step(
        self,
        obs: np.ndarray,
        prev_action: int,
        reward: float,
        cost: float,
        done: bool,
        is_first: bool,
    ) -> None:
        self._cur_obs.append(np.asarray(obs, dtype=np.float32))
        self._cur_act.append(int(prev_action))
        self._cur_rew.append(float(reward))
        self._cur_cost.append(float(cost))
        self._cur_done.append(bool(done))
        self._cur_is_first.append(bool(is_first))

    def finish_episode(self) -> None:
        if len(self._cur_obs) < 2:
            self._reset_current()
            return

        ep = {
            "obs": np.stack(self._cur_obs, axis=0),
            "action": np.asarray(self._cur_act, dtype=np.int64),
            "reward": np.asarray(self._cur_rew, dtype=np.float32),
            "cost": np.asarray(self._cur_cost, dtype=np.float32),
            "done": np.asarray(self._cur_done, dtype=np.float32),
            "is_first": np.asarray(self._cur_is_first, dtype=np.float32),
        }
        self.episodes.append(ep)
        self.total_steps += len(ep["obs"])

        trimmed = False
        while self.total_steps > self.capacity_steps and len(self.episodes) > 1:
            removed = self.episodes.pop(0)
            self.total_steps -= len(removed["obs"])
            trimmed = True

        if trimmed:
            self._rebuild_risky_index()
        else:
            ep_idx = len(self.episodes) - 1
            for t in np.where(ep["cost"] >= self.risk_threshold)[0]:
                self.risky_indices.append((ep_idx, int(t)))

        self._reset_current()

    def _rebuild_risky_index(self) -> None:
        self.risky_indices = []
        for ep_idx, ep in enumerate(self.episodes):
            for t in np.where(ep["cost"] >= self.risk_threshold)[0]:
                self.risky_indices.append((ep_idx, int(t)))

    def can_sample(self, min_steps: int = 500) -> bool:
        return self.total_steps >= min_steps and len(self.episodes) >= 3

    def sample(self, batch_size: int, seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
        n_risk = int(batch_size * self.risk_sample_ratio) if len(self.risky_indices) > 0 else 0
        n_unif = batch_size - n_risk

        obs_b = np.zeros((batch_size, seq_len, *self.obs_shape), dtype=np.float32)
        act_b = np.zeros((batch_size, seq_len), dtype=np.int64)
        rew_b = np.zeros((batch_size, seq_len), dtype=np.float32)
        cost_b = np.zeros((batch_size, seq_len), dtype=np.float32)
        done_b = np.zeros((batch_size, seq_len), dtype=np.float32)
        first_b = np.zeros((batch_size, seq_len), dtype=np.float32)
        valid_b = np.zeros((batch_size, seq_len), dtype=np.float32)

        lengths = np.array([len(ep["obs"]) for ep in self.episodes], dtype=np.float64)
        ep_probs = lengths / lengths.sum()

        def _fill(slot: int, ep: dict[str, np.ndarray], start: int) -> None:
            L = len(ep["obs"])
            end = min(L, start + seq_len)
            clen = end - start
            obs_b[slot, :clen] = ep["obs"][start:end]
            act_b[slot, :clen] = ep["action"][start:end]
            rew_b[slot, :clen] = ep["reward"][start:end]
            cost_b[slot, :clen] = ep["cost"][start:end]
            done_b[slot, :clen] = ep["done"][start:end]
            first_b[slot, :clen] = ep["is_first"][start:end]
            valid_b[slot, :clen] = 1.0
            if clen < seq_len:
                first_b[slot, clen] = 1.0

        for i in range(n_unif):
            ep = self.episodes[int(self.rng.choice(len(self.episodes), p=ep_probs))]
            max_start = max(0, len(ep["obs"]) - seq_len)
            start = int(self.rng.integers(0, max_start + 1)) if max_start > 0 else 0
            _fill(i, ep, start)

        for j in range(n_risk):
            ep_idx, t_risk = self.risky_indices[int(self.rng.integers(0, len(self.risky_indices)))]
            ep = self.episodes[ep_idx]
            L = len(ep["obs"])
            low = max(0, t_risk - seq_len + 2)
            high = max(low, min(t_risk, max(0, L - seq_len)))
            start = int(self.rng.integers(low, high + 1)) if high > low else low
            _fill(n_unif + j, ep, start)

        return {
            "obs": torch.as_tensor(obs_b, device=device),
            "prev_action": torch.as_tensor(act_b, device=device),
            "reward": torch.as_tensor(rew_b, device=device),
            "cost": torch.as_tensor(cost_b, device=device),
            "done": torch.as_tensor(done_b, device=device),
            "is_first": torch.as_tensor(first_b, device=device),
            "valid": torch.as_tensor(valid_b, device=device),
        }
