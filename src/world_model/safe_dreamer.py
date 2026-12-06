"""Safe-Interactive Dreamer v2: Physics-Anchored Residual World Model + PID-Lagrangian Imagination RL.

Key upgrades over v1 (PLAN_v2 Sections 4.2 & 5):
1. ResidualDynamicsHead anchored on Constant-Velocity (CV) integration:
   Predicts interactive acceleration/lane-change residuals on persistent slots so 1-step and
   multi-step open-loop prior error beats the Constant Velocity baseline (Gate G3!).
2. Full E3 ablation switches cleanly integrated:
   - `use_safety`: False -> Dreamer (w/o Lag)
   - `use_cost_weighting`: False -> uniform BCE cost loss (w/o Cost Weighting)
   - `risk_sample_ratio`: 0.0 -> uniform replay sampling (w/o Risk Sampling)
   - `fixed_lagrange`: float -> fixed constant lambda instead of PID controller
   - `encoder_type`: "attention" vs "mlp"
   - `obs_mode`: "persistent" vs "distance_sorted" vs "oracle"
3. Log-space / damped PID-Lagrangian + shared frozen cost budget `d` (identical to PPO-Lag / RecPPO-Lag).
4. Optional 5-head prior/cost uncertainty ensemble or standard single-head risk filter for E6.
5. CPFS-friendly JSONL logging + latest/final checkpointing + 100-episode paired evaluation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import os
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import (
    EntityAttentionEncoder,
    MLPEncoder,
    ObsDecoder,
    ResidualDynamicsHead,
    ScalarHead,
    CostHead,
    cv_step_obs,
    symlog,
    symexp,
)
from .rssm import DiscreteRSSM, RSSMState
from .replay_buffer import SequenceReplayBuffer
from src.baselines.lagrangian_sb3 import PIDLagrangian


@dataclass
class DreamerConfig:
    num_entities: int = 9  # 1 ego + 8 persistent tracked NPCs
    entity_feat_dim: int = 10  # 10 for persistent/distance_sorted, 13 for oracle
    action_dim: int = 5
    encoder_type: str = "attention"  # "attention" or "mlp"
    embed_dim: int = 256
    deter_dim: int = 256
    stoch_dim: int = 16
    num_classes: int = 16
    hidden_dim: int = 256

    # World model training
    wm_lr: float = 3e-4
    actor_lr: float = 1e-4
    critic_lr: float = 2e-4
    grad_clip: float = 100.0
    kl_free_nats: float = 1.0
    kl_dyn_scale: float = 0.5
    kl_rep_scale: float = 0.1
    res_loss_weight: float = 2.0  # meter-scaled MSE weight on physics-anchored persistent residual
    cost_loss_weight: float = 3.0
    use_cost_weighting: bool = True
    cost_pos_weight: float = 5.0
    cost_crash_weight: float = 15.0

    # Imagination RL
    imag_horizon: int = 15
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 8e-3
    ema_tau: float = 0.02

    # Safety / PID-Lagrangian (shared cost budget `cost_limit = d` from Gate G1)
    use_safety: bool = True
    cost_limit: float = 0.04
    pid_kp: float = 0.25
    pid_ki: float = 0.005
    pid_kd: float = 0.05
    lagrange_init: float = 0.15
    lagrange_max: float = 3.0
    lagrange_warmup_updates: int = 250
    lagrange_update_every: int = 10
    fixed_lagrange: float | None = None  # E3 ablation: set e.g. 1.0 to disable PID

    # Batch / replay
    batch_size: int = 32
    seq_len: int = 24
    risk_sample_ratio: float = 0.35
    train_every: int = 4
    grad_steps: int = 1
    dt: float = 0.5


class DiscreteActor(nn.Module):
    def __init__(self, feat_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.distributions.Categorical:
        logits = self.net(feat)
        probs = F.softmax(logits, dim=-1)
        probs = 0.99 * probs + 0.01 / probs.shape[-1]
        return torch.distributions.Categorical(probs=probs)


class SafeInteractiveDreamerV2(nn.Module):
    def __init__(self, cfg: DreamerConfig, device: torch.device | str = "cuda"):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)

        if cfg.encoder_type == "attention":
            self.encoder: nn.Module = EntityAttentionEncoder(
                num_entities=cfg.num_entities,
                feat_dim=cfg.entity_feat_dim,
                d_model=64,
                num_heads=4,
                num_layers=2,
                embed_dim=cfg.embed_dim,
            )
        elif cfg.encoder_type == "mlp":
            self.encoder = MLPEncoder(
                num_entities=cfg.num_entities,
                feat_dim=cfg.entity_feat_dim,
                embed_dim=cfg.embed_dim,
            )
        else:
            raise ValueError(f"Unknown encoder_type: {cfg.encoder_type}")

        self.rssm = DiscreteRSSM(
            embed_dim=cfg.embed_dim,
            action_dim=cfg.action_dim,
            deter_dim=cfg.deter_dim,
            stoch_dim=cfg.stoch_dim,
            num_classes=cfg.num_classes,
            hidden_dim=cfg.hidden_dim,
        )
        feat_dim = self.rssm.feat_dim

        self.decoder = ObsDecoder(
            feat_dim_in=feat_dim,
            num_entities=cfg.num_entities,
            entity_feat_dim=cfg.entity_feat_dim,
            hidden_dim=cfg.hidden_dim,
        )
        # Physics-anchored residual dynamics head (operates on PRIOR feature to predict CV residual!)
        self.res_head = ResidualDynamicsHead(
            feat_dim_in=feat_dim,
            num_entities=cfg.num_entities,
            entity_feat_dim=cfg.entity_feat_dim,
            hidden_dim=cfg.hidden_dim,
        )
        self.rew_head = ScalarHead(feat_dim, cfg.hidden_dim)
        self.cont_head = ScalarHead(feat_dim, cfg.hidden_dim)
        self.cost_head = CostHead(feat_dim, cfg.hidden_dim)

        self.actor = DiscreteActor(feat_dim, cfg.action_dim, cfg.hidden_dim)
        self.rew_critic = ScalarHead(feat_dim, cfg.hidden_dim)
        self.rew_critic_target = copy.deepcopy(self.rew_critic)
        self.cost_critic = ScalarHead(feat_dim, cfg.hidden_dim)
        self.cost_critic_target = copy.deepcopy(self.cost_critic)

        for p in self.rew_critic_target.parameters():
            p.requires_grad_(False)
        for p in self.cost_critic_target.parameters():
            p.requires_grad_(False)

        self.to(self.device)

        self.wm_params = (
            list(self.encoder.parameters())
            + list(self.rssm.parameters())
            + list(self.decoder.parameters())
            + list(self.res_head.parameters())
            + list(self.rew_head.parameters())
            + list(self.cont_head.parameters())
            + list(self.cost_head.parameters())
        )
        self.wm_opt = torch.optim.AdamW(self.wm_params, lr=cfg.wm_lr, weight_decay=1e-5)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg.actor_lr, weight_decay=1e-5)
        self.critic_params = list(self.rew_critic.parameters()) + list(self.cost_critic.parameters())
        self.critic_opt = torch.optim.AdamW(self.critic_params, lr=cfg.critic_lr, weight_decay=1e-5)

        self.ret_lo = 0.0
        self.ret_hi = 1.0
        self.cost_ret_hi = 1.0
        self.ac_updates = 0

        init_lam = (
            float(cfg.fixed_lagrange)
            if (cfg.use_safety and cfg.fixed_lagrange is not None)
            else (cfg.lagrange_init if cfg.use_safety else 0.0)
        )
        self.lagrangian = PIDLagrangian(
            cost_limit=cfg.cost_limit,
            kp=cfg.pid_kp,
            ki=cfg.pid_ki,
            kd=cfg.pid_kd,
            init_val=init_lam,
            max_val=cfg.lagrange_max,
        )

    @torch.no_grad()
    def _update_targets(self) -> None:
        tau = self.cfg.ema_tau
        for p, tp in zip(self.rew_critic.parameters(), self.rew_critic_target.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, tp in zip(self.cost_critic.parameters(), self.cost_critic_target.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        prev_state: RSSMState | None,
        prev_action: int,
        is_first: bool,
        deterministic: bool = False,
        use_imag_filter: bool = False,
        filter_horizon: int = 5,
        filter_cost_thresh: float = 0.35,
    ) -> tuple[int, RSSMState, dict[str, float]]:
        self.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        embed = self.encoder(obs_t)

        if prev_state is None or is_first:
            prev_state = self.rssm.initial_state(1, self.device)
            prev_act_oh = torch.zeros(1, self.cfg.action_dim, device=self.device)
            first_t = torch.ones(1, device=self.device)
        else:
            prev_act_oh = F.one_hot(
                torch.tensor([prev_action], device=self.device), self.cfg.action_dim
            ).float()
            first_t = torch.zeros(1, device=self.device)

        post, _ = self.rssm.obs_step(
            prev_state, prev_act_oh, embed, is_first=first_t, deterministic=deterministic
        )
        feat = post.feat()
        dist = self.actor(feat)
        action = int(dist.probs.argmax(dim=-1).item()) if deterministic else int(dist.sample().item())

        pred_cost_now = float(self.cost_head.predict_prob(feat).item())
        info = {"pred_cost": pred_cost_now, "intervened": 0.0}

        if use_imag_filter:
            A = self.cfg.action_dim
            st = RSSMState(
                deter=post.deter.repeat(A, 1),
                stoch=post.stoch.repeat(A, 1, 1),
                logits=post.logits.repeat(A, 1, 1),
            )
            first_actions = torch.arange(A, device=self.device)
            max_risk = torch.zeros(A, device=self.device)
            cum_rew = torch.zeros(A, device=self.device)
            discount = torch.ones(A, device=self.device)
            for h in range(filter_horizon):
                a_step = first_actions if h == 0 else self.actor(st.feat()).probs.argmax(dim=-1)
                st = self.rssm.img_step(st, a_step, deterministic=True)
                f_h = st.feat()
                c_h = self.cost_head.predict_prob(f_h)
                r_h = symexp(self.rew_head(f_h))
                cont_h = torch.sigmoid(self.cont_head(f_h))
                max_risk = torch.maximum(max_risk, torch.maximum(c_h, 1.0 - cont_h))
                cum_rew = cum_rew + discount * r_h
                discount = discount * self.cfg.gamma * cont_h
            if float(max_risk[action].item()) > filter_cost_thresh:
                safe_mask = max_risk <= filter_cost_thresh
                if safe_mask.any():
                    scores = torch.where(safe_mask, cum_rew, torch.full_like(cum_rew, -1e9))
                    new_action = int(scores.argmax().item())
                else:
                    new_action = int(max_risk.argmin().item())
                if new_action != action:
                    info["intervened"] = 1.0
                    action = new_action
        return action, post, info

    def train_world_model(self, batch: dict[str, torch.Tensor]) -> tuple[RSSMState, dict[str, float]]:
        self.train()
        obs = batch["obs"]
        prev_action = batch["prev_action"]
        reward = batch["reward"]
        cost = batch["cost"]
        done = batch["done"]
        is_first = batch["is_first"]
        valid = batch["valid"]

        embeds = self.encoder(obs)
        post, prior = self.rssm.observe_sequence(embeds, prev_action, is_first)
        post_feat = post.feat()
        prior_feat = prior.feat()

        # 1. Direct posterior observation reconstruction (MSE on normalized kinematics)
        pres_logits, pred_kin = self.decoder(post_feat)
        true_pres = obs[..., 0]
        true_kin = obs[..., 1:]

        valid_n = valid.unsqueeze(-1)
        pres_loss = (
            F.binary_cross_entropy_with_logits(pres_logits, true_pres, reduction="none") * valid_n
        ).sum() / (valid_n.sum() * self.cfg.num_entities + 1e-6)

        slot_w = torch.ones(self.cfg.num_entities, device=self.device)
        slot_w[0] = 2.0
        # Meter-balanced weights on kin (obs[..., 1:]): dx/100, dy/16, dvx/15, dvy/5
        feat_w = torch.ones(self.cfg.entity_feat_dim - 1, device=self.device)
        feat_w[0] = 40.0  # dx/100
        feat_w[1] = 16.0  # dy/16
        feat_w[2] = 6.0   # dvx/15
        feat_w[3] = 4.0   # dvy/5
        kin_mask = (true_pres > 0.5).float() * valid_n * slot_w.view(1, 1, -1)
        kin_err = (((pred_kin - true_kin) ** 2) * feat_w.view(1, 1, 1, -1)).mean(dim=-1)
        kin_loss = (kin_err * kin_mask).sum() / (kin_mask.sum() + 1e-6)
        obs_loss = pres_loss + 25.0 * kin_loss

        # 2. Physics-anchored 1-step PRIOR residual dynamics loss on persistent transitions
        # Predicts delta over Constant Velocity integration cv_step_obs(obs[:, t-1]) using (prior_feat[:, t], obs[:, t-1])
        obs_prev = obs[:, :-1]
        obs_curr = obs[:, 1:]
        cv_pred = cv_step_obs(obs_prev, dt=self.cfg.dt)
        true_delta = obs_curr[..., 1:] - cv_pred[..., 1:]  # (B, T-1, N, F-1)
        pred_delta = self.res_head(prior_feat[:, 1:], obs_prev.detach())

        # Persistent transition mask: exclude newly-evicted slots (age == 1 => age_norm <= 0.06) so no teleport noise!
        trans_valid = valid[:, 1:] * (1.0 - is_first[:, 1:]) * (1.0 - done[:, :-1])
        same_vehicle = torch.ones_like(obs_curr[..., 0], dtype=torch.bool)
        if self.cfg.entity_feat_dim >= 10:
            same_vehicle[..., 1:] = obs_curr[..., 1:, 9] >= 0.08
        persist_mask = (
            (obs_prev[..., 0] > 0.5) & (obs_curr[..., 0] > 0.5) & same_vehicle
        ).float() * trans_valid.unsqueeze(-1)
        # Actual meter / m/s scale so residual gradients have O(1) magnitude instead of 1e-5!
        dx_err_m = (pred_delta[..., 0] - true_delta[..., 0]) * 100.0
        dy_err_m = (pred_delta[..., 1] - true_delta[..., 1]) * 16.0
        dvx_err = (pred_delta[..., 2] - true_delta[..., 2]) * 15.0
        dvy_err = (pred_delta[..., 3] - true_delta[..., 3]) * 5.0
        other_err = ((pred_delta[..., 4:] - true_delta[..., 4:]) ** 2).mean(dim=-1)
        res_err = 0.5 * (dx_err_m ** 2 + dy_err_m ** 2) + 0.15 * (dvx_err ** 2 + dvy_err ** 2) + 1.5 * other_err
        res_loss = (res_err * persist_mask).sum() / (persist_mask.sum() + 1e-6)

        outcome_mask = valid * (1.0 - is_first)
        outcome_denom = outcome_mask.sum() + 1e-6

        # 3. Reward loss (symlog)
        rew_loss = (((self.rew_head(post_feat) - symlog(reward)) ** 2) * outcome_mask).sum() / outcome_denom

        # 4. Continue loss
        cont_weights = torch.where(done > 0.5, torch.full_like(done, 10.0), torch.ones_like(done))
        cont_loss = (
            F.binary_cross_entropy_with_logits(self.cont_head(post_feat), 1.0 - done, reduction="none")
            * cont_weights
            * outcome_mask
        ).sum() / outcome_denom

        # 5. Dense safety cost loss (supports E3 ablation `use_cost_weighting=False`)
        pred_cost_logits = self.cost_head(post_feat)
        if self.cfg.use_cost_weighting:
            cost_weights = torch.ones_like(cost)
            cost_weights = torch.where(cost >= 0.15, torch.full_like(cost, self.cfg.cost_pos_weight), cost_weights)
            cost_weights = torch.where(cost >= 0.90, torch.full_like(cost, self.cfg.cost_crash_weight), cost_weights)
        else:
            cost_weights = torch.ones_like(cost)
        cost_loss = (
            F.binary_cross_entropy_with_logits(pred_cost_logits, cost.clamp(0.0, 1.0), reduction="none")
            * cost_weights
            * outcome_mask
        ).sum() / outcome_denom

        # 6. Balanced KL loss
        kl_loss, raw_kl = self.rssm.kl_loss(
            post.logits, prior.logits,
            free_nats=self.cfg.kl_free_nats,
            dyn_scale=self.cfg.kl_dyn_scale,
            rep_scale=self.cfg.kl_rep_scale,
        )

        cost_w = self.cfg.cost_loss_weight if self.cfg.use_safety else 0.5
        wm_loss = (
            obs_loss
            + self.cfg.res_loss_weight * res_loss
            + 2.0 * rew_loss
            + 1.0 * cont_loss
            + cost_w * cost_loss
            + kl_loss
        )

        self.wm_opt.zero_grad()
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm_params, self.cfg.grad_clip)
        self.wm_opt.step()

        return post.detach(), {
            "wm_loss": float(wm_loss.item()),
            "obs_loss": float(obs_loss.item()),
            "res_loss": float(res_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "cost_loss": float(cost_loss.item()),
            "kl": float(raw_kl.item()),
        }

    def _compute_lambda_returns(self, rewards, values, continues):
        H = rewards.shape[0]
        returns = torch.zeros_like(rewards)
        next_ret = values[-1]
        for t in reversed(range(H)):
            disc = self.cfg.gamma * continues[t]
            next_ret = rewards[t] + disc * ((1.0 - self.cfg.gae_lambda) * values[t + 1] + self.cfg.gae_lambda * next_ret)
            returns[t] = next_ret
        return returns

    def train_actor_critic(self, post_states: RSSMState, valid: torch.Tensor, done: torch.Tensor) -> dict[str, float]:
        self.train()
        start_mask = (valid > 0.5) & (done < 0.5)
        if not start_mask.any():
            return {}

        sd, ss, sl = post_states.deter[start_mask], post_states.stoch[start_mask], post_states.logits[start_mask]
        if sd.shape[0] > 256:
            idx = torch.randperm(sd.shape[0], device=self.device)[:256]
            sd, ss, sl = sd[idx], ss[idx], sl[idx]
        state = RSSMState(sd, ss, sl)

        for p in self.wm_params:
            p.requires_grad_(False)

        feats = [state.feat()]
        log_probs, entropies, imag_rews, imag_costs, imag_conts = [], [], [], [], []
        for _ in range(self.cfg.imag_horizon):
            f_t = state.feat().detach()
            dist = self.actor(f_t)
            act = dist.sample()
            log_probs.append(dist.log_prob(act))
            entropies.append(dist.entropy())
            with torch.no_grad():
                state = self.rssm.img_step(state, act, deterministic=False)
                nf = state.feat()
                r_hat = symexp(self.rew_head(nf)).clamp(-12.0, 5.0)
                c_hat = self.cost_head.predict_prob(nf)
                cont_hat = torch.sigmoid(self.cont_head(nf))
            feats.append(nf)
            imag_rews.append(r_hat)
            imag_costs.append(c_hat)
            imag_conts.append(cont_hat)

        for p in self.wm_params:
            p.requires_grad_(True)

        feats_t = torch.stack(feats, 0)
        log_probs_t = torch.stack(log_probs, 0)
        entropies_t = torch.stack(entropies, 0)
        imag_rews_t = torch.stack(imag_rews, 0)
        imag_costs_t = torch.stack(imag_costs, 0)
        imag_conts_t = torch.stack(imag_conts, 0)

        with torch.no_grad():
            ones = torch.ones_like(imag_conts_t[:1])
            weights = torch.cumprod(torch.cat([ones, self.cfg.gamma * imag_conts_t[:-1]], 0), 0)
            v_r = symexp(self.rew_critic_target(feats_t))
            v_c = F.softplus(self.cost_critic_target(feats_t))
            rew_ret = self._compute_lambda_returns(imag_rews_t, v_r, imag_conts_t)
            cost_ret = self._compute_lambda_returns(imag_costs_t, v_c, imag_conts_t)

            self.ret_lo = 0.99 * self.ret_lo + 0.01 * float(torch.quantile(rew_ret, 0.05).item())
            self.ret_hi = 0.99 * self.ret_hi + 0.01 * float(torch.quantile(rew_ret, 0.95).item())
            rew_scale = max(1.0, self.ret_hi - self.ret_lo)
            self.cost_ret_hi = 0.99 * self.cost_ret_hi + 0.01 * float(torch.quantile(cost_ret, 0.95).item())
            cost_scale = max(0.5, self.cost_ret_hi)

            rew_adv = (rew_ret - v_r[:-1]) / rew_scale
            cost_adv = (cost_ret - v_c[:-1]) / cost_scale

            self.ac_updates += 1
            if self.cfg.use_safety:
                if self.cfg.fixed_lagrange is not None:
                    lam_val = float(self.cfg.fixed_lagrange)
                    self.lagrangian.value = lam_val
                else:
                    if (
                        self.ac_updates >= self.cfg.lagrange_warmup_updates
                        and self.ac_updates % self.cfg.lagrange_update_every == 0
                    ):
                        mean_ic = float((imag_costs_t * weights).sum().item() / (weights.sum().item() + 1e-6))
                        self.lagrangian.update(mean_ic)
                    lam_val = self.lagrangian.value
                total_adv = (rew_adv - lam_val * cost_adv) / (1.0 + 0.35 * lam_val)
            else:
                lam_val = 0.0
                total_adv = rew_adv

        actor_loss = -(weights * (log_probs_t * total_adv.detach() + self.cfg.entropy_coef * entropies_t)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
        self.actor_opt.step()

        feats_in = feats_t[:-1].detach()
        rew_cl = (weights * (self.rew_critic(feats_in) - symlog(rew_ret.detach())) ** 2).mean()
        cost_cl = (weights * (F.softplus(self.cost_critic(feats_in)) - cost_ret.detach()) ** 2).mean()
        self.critic_opt.zero_grad()
        (rew_cl + cost_cl).backward()
        nn.utils.clip_grad_norm_(self.critic_params, self.cfg.grad_clip)
        self.critic_opt.step()
        self._update_targets()

        return {
            "actor_loss": float(actor_loss.item()),
            "imag_rew": float(imag_rews_t.mean().item()),
            "imag_cost": float(imag_costs_t.mean().item()),
            "lagrange": float(lam_val),
        }

    @torch.no_grad()
    def open_loop_rollout_residual(
        self,
        obs_seq: torch.Tensor,
        prev_actions: torch.Tensor,
        is_first: torch.Tensor,
        context_len: int = 5,
    ) -> dict[str, torch.Tensor]:
        """Pure open-loop multi-step rollout using physics-anchored residual predictor (zero teacher forcing)."""
        self.eval()
        B, T = obs_seq.shape[:2]
        embeds = self.encoder(obs_seq[:, :context_len])
        post_ctx, _ = self.rssm.observe_sequence(
            embeds, prev_actions[:, :context_len], is_first[:, :context_len]
        )
        state = RSSMState(post_ctx.deter[:, -1], post_ctx.stoch[:, -1], post_ctx.logits[:, -1])

        cur_obs_res = obs_seq[:, context_len - 1].clone()
        cur_obs_cv = obs_seq[:, context_len - 1].clone()

        pred_res_list, pred_direct_list, pred_cv_list, pred_cost_list = [], [], [], []

        for t in range(context_len, T):
            state = self.rssm.img_step(state, prev_actions[:, t], deterministic=True)
            f = state.feat()

            # Direct decoder output (for diagnostic decomposition)
            direct_obs = self.decoder.reconstruct(f)
            pres_bin = direct_obs[..., 0]

            # Residual physics-anchored open-loop step (pure open-loop: feeds OWN cur_obs_res!)
            cv_from_res = cv_step_obs(cur_obs_res, dt=self.cfg.dt)
            delta = self.res_head(f, cur_obs_res)
            next_kin_res = torch.clamp(cv_from_res[..., 1:] + delta, -5.0, 5.0)
            # For vehicles predicted to remain present, use residual; newly appearing use direct decoder
            keep_mask = ((cur_obs_res[..., 0] > 0.5) & (pres_bin > 0.5)).unsqueeze(-1).float()
            new_mask = ((cur_obs_res[..., 0] <= 0.5) & (pres_bin > 0.5)).unsqueeze(-1).float()
            combined_kin = keep_mask * next_kin_res + new_mask * direct_obs[..., 1:]
            cur_obs_res = torch.cat([pres_bin.unsqueeze(-1), combined_kin], dim=-1)

            # Pure Constant Velocity (CV) open-loop baseline
            cur_obs_cv = cv_step_obs(cur_obs_cv, dt=self.cfg.dt)

            pred_res_list.append(cur_obs_res)
            pred_direct_list.append(direct_obs)
            pred_cv_list.append(cur_obs_cv)
            pred_cost_list.append(self.cost_head.predict_prob(f))

        return {
            "pred_res": torch.stack(pred_res_list, 1),
            "pred_direct": torch.stack(pred_direct_list, 1),
            "pred_cv": torch.stack(pred_cv_list, 1),
            "pred_cost": torch.stack(pred_cost_list, 1),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "cfg": self.cfg.__dict__,
                "model": self.state_dict(),
                "lagrangian": self.lagrangian.state_dict(),
                "ret_lo": self.ret_lo,
                "ret_hi": self.ret_hi,
                "cost_ret_hi": self.cost_ret_hi,
                "ac_updates": self.ac_updates,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: torch.device | str = "cuda") -> "SafeInteractiveDreamerV2":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = DreamerConfig(**ckpt["cfg"])
        agent = cls(cfg, device=device)
        agent.load_state_dict(ckpt["model"])
        agent.lagrangian.load_state_dict(ckpt["lagrangian"])
        agent.ret_lo = ckpt["ret_lo"]
        agent.ret_hi = ckpt["ret_hi"]
        agent.cost_ret_hi = ckpt["cost_ret_hi"]
        agent.ac_updates = ckpt.get("ac_updates", 0)
        return agent
