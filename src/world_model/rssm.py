"""DreamerV3-style Discrete Categorical RSSM (v2, fast Gumbel-Max straight-through)."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RSSMState:
    deter: torch.Tensor
    stoch: torch.Tensor
    logits: torch.Tensor

    def feat(self) -> torch.Tensor:
        stoch_flat = self.stoch.reshape(*self.deter.shape[:-1], -1)
        return torch.cat([self.deter, stoch_flat], dim=-1)

    def detach(self) -> "RSSMState":
        return RSSMState(
            deter=self.deter.detach(),
            stoch=self.stoch.detach(),
            logits=self.logits.detach(),
        )


class DiscreteRSSM(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        action_dim: int = 5,
        deter_dim: int = 256,
        stoch_dim: int = 16,
        num_classes: int = 16,
        hidden_dim: int = 256,
        unimix: float = 0.01,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.num_classes = num_classes
        self.stoch_flat_dim = stoch_dim * num_classes
        self.feat_dim = deter_dim + self.stoch_flat_dim
        self.unimix = unimix

        self.img_in = nn.Sequential(
            nn.Linear(self.stoch_flat_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(hidden_dim, deter_dim)
        self.deter_norm = nn.LayerNorm(deter_dim)

        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_flat_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_flat_dim),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> RSSMState:
        return RSSMState(
            deter=torch.zeros(batch_size, self.deter_dim, device=device),
            stoch=torch.zeros(batch_size, self.stoch_dim, self.num_classes, device=device),
            logits=torch.zeros(batch_size, self.stoch_dim, self.num_classes, device=device),
        )

    def _apply_unimix(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        if self.unimix > 0.0:
            probs = (1.0 - self.unimix) * probs + self.unimix / self.num_classes
        return torch.log(probs.clamp_min(1e-8))

    def _sample_stoch(self, logits: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        if deterministic:
            idx = probs.argmax(dim=-1)
            return F.one_hot(idx, self.num_classes).float()
        gumbel = -torch.empty_like(logits).exponential_().clamp_min(1e-8).log()
        idx = (logits + gumbel).argmax(dim=-1)
        hard = F.one_hot(idx, self.num_classes).float()
        return hard + probs - probs.detach()

    def img_step(
        self,
        prev_state: RSSMState,
        prev_action: torch.Tensor,
        deterministic: bool = False,
    ) -> RSSMState:
        if prev_action.dim() == 1 or prev_action.shape[-1] != self.action_dim:
            action_oh = F.one_hot(prev_action.long(), self.action_dim).float()
        else:
            action_oh = prev_action.float()

        stoch_flat = prev_state.stoch.reshape(prev_state.deter.shape[0], -1)
        x = self.img_in(torch.cat([stoch_flat, action_oh], dim=-1))
        deter = self.deter_norm(self.gru(x, prev_state.deter))

        raw_logits = self.prior_net(deter).reshape(-1, self.stoch_dim, self.num_classes)
        logits = self._apply_unimix(raw_logits)
        stoch = self._sample_stoch(logits, deterministic=deterministic)
        return RSSMState(deter=deter, stoch=stoch, logits=logits)

    def obs_step(
        self,
        prev_state: RSSMState,
        prev_action: torch.Tensor,
        embed: torch.Tensor,
        is_first: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[RSSMState, RSSMState]:
        if is_first is not None:
            mask = (1.0 - is_first.float()).unsqueeze(-1)
            prev_state = RSSMState(
                deter=prev_state.deter * mask,
                stoch=prev_state.stoch * mask.unsqueeze(-1),
                logits=prev_state.logits * mask.unsqueeze(-1),
            )
            if prev_action.dim() == 1:
                action_oh = F.one_hot(prev_action.long(), self.action_dim).float() * mask
            else:
                action_oh = prev_action.float() * mask
        else:
            action_oh = prev_action

        prior = self.img_step(prev_state, action_oh, deterministic=deterministic)
        raw_post = self.post_net(torch.cat([prior.deter, embed], dim=-1)).reshape(
            -1, self.stoch_dim, self.num_classes
        )
        post_logits = self._apply_unimix(raw_post)
        post_stoch = self._sample_stoch(post_logits, deterministic=deterministic)
        post = RSSMState(deter=prior.deter, stoch=post_stoch, logits=post_logits)
        return post, prior

    def observe_sequence(
        self,
        embeds: torch.Tensor,
        prev_actions: torch.Tensor,
        is_first: torch.Tensor,
        init_state: RSSMState | None = None,
    ) -> tuple[RSSMState, RSSMState]:
        B, T = embeds.shape[:2]
        device = embeds.device
        state = self.initial_state(B, device) if init_state is None else init_state

        post_d, post_s, post_l = [], [], []
        prior_d, prior_s, prior_l = [], [], []

        for t in range(T):
            prev_act = F.one_hot(prev_actions[:, t].long(), self.action_dim).float()
            post, prior = self.obs_step(state, prev_act, embeds[:, t], is_first[:, t])
            state = post
            post_d.append(post.deter); post_s.append(post.stoch); post_l.append(post.logits)
            prior_d.append(prior.deter); prior_s.append(prior.stoch); prior_l.append(prior.logits)

        return (
            RSSMState(torch.stack(post_d, 1), torch.stack(post_s, 1), torch.stack(post_l, 1)),
            RSSMState(torch.stack(prior_d, 1), torch.stack(prior_s, 1), torch.stack(prior_l, 1)),
        )

    @staticmethod
    def kl_loss(
        post_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        free_nats: float = 1.0,
        dyn_scale: float = 0.5,
        rep_scale: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        post_probs = F.softmax(post_logits, dim=-1)

        def _kl(p_probs, p_log, q_log):
            return (p_probs * (p_log - q_log)).sum(dim=-1).sum(dim=-1)

        kl_dyn = _kl(post_probs.detach(), post_logits.detach(), prior_logits)
        kl_rep = _kl(post_probs, post_logits, prior_logits.detach())
        total = dyn_scale * torch.clamp(kl_dyn, min=free_nats).mean() + rep_scale * torch.clamp(kl_rep, min=free_nats).mean()
        return total, kl_dyn.mean().detach()
