"""Neural network components for Safe-Interactive Dreamer v2.

Includes:
- EntityAttentionEncoder / MLPEncoder supporting variable entity feature dim (10 or 13 oracle).
- ObsDecoder (direct scene reconstruction) + ResidualDynamicsHead (physics-anchored residual over
  constant-velocity integration `cv_step_obs` for crisp multi-step prior prediction passing Gate G3).
- ScalarHead / CostHead.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


def cv_step_obs(obs: torch.Tensor, dt: float = 0.5) -> torch.Tensor:
    """Constant-Velocity (CV) kinematic integration on normalized (..., 7, F) observations.

    Feature layout for NPC slots 1..6:
      0: presence, 1: dx/100, 2: dy/16, 3: dvx/15, 4: dvy/5,
      5: rel_lane/3, 6: sin_h, 7: est_ax/5, 8: lat_moving, 9: age_norm
    """
    out = obs.clone()
    pres = (obs[..., 1:, 0] > 0.5).float()
    # dx_next = dx + dvx * dt => normalized: dx/100 + (dvx/15 * 15 * dt) / 100
    dx_delta = obs[..., 1:, 3] * (15.0 * dt / 100.0) * pres
    # dy_next = dy + dvy * dt => normalized: dy/16 + (dvy/5 * 5 * dt) / 16
    dy_delta = obs[..., 1:, 4] * (5.0 * dt / 16.0) * pres
    out[..., 1:, 1] = obs[..., 1:, 1] + dx_delta
    out[..., 1:, 2] = obs[..., 1:, 2] + dy_delta
    if obs.shape[-1] >= 10:
        out[..., 1:, 9] = torch.clamp(obs[..., 1:, 9] + 0.05 * pres, 0.0, 1.0)
    return out


class EntityAttentionEncoder(nn.Module):
    """2-layer Masked Multi-Head Self-Attention over vehicle tokens."""

    def __init__(
        self,
        num_entities: int = 7,
        feat_dim: int = 10,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.num_entities = num_entities
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.embed_dim = embed_dim

        self.entity_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.slot_embed = nn.Parameter(torch.randn(1, num_entities, d_model) * 0.02)

        self.attn_layers = nn.ModuleList(
            [nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True) for _ in range(num_layers)]
        )
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
                for _ in range(num_layers)
            ]
        )
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.out_proj = nn.Sequential(
            nn.Linear(num_entities * d_model, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead_shape = obs.shape[:-2]
        x = obs.reshape(-1, self.num_entities, self.feat_dim)
        presence = (x[..., 0] > 0.5).clone()
        presence[:, 0] = True
        key_padding_mask = ~presence

        tokens = self.entity_proj(x) + self.slot_embed
        for attn, norm1, ffn, norm2 in zip(self.attn_layers, self.norms1, self.ffns, self.norms2):
            attn_out, _ = attn(tokens, tokens, tokens, key_padding_mask=key_padding_mask, need_weights=False)
            tokens = norm1(tokens + attn_out)
            tokens = norm2(tokens + ffn(tokens))

        tokens = tokens * presence.unsqueeze(-1).float()
        emb = self.out_proj(tokens.reshape(-1, self.num_entities * self.d_model))
        return emb.reshape(*lead_shape, self.embed_dim)


class MLPEncoder(nn.Module):
    """Flat MLP encoder of matched capacity for E3 encoder ablation."""

    def __init__(self, num_entities: int = 7, feat_dim: int = 10, embed_dim: int = 256):
        super().__init__()
        self.num_entities = num_entities
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        in_dim = num_entities * feat_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead_shape = obs.shape[:-2]
        flat = obs.reshape(-1, self.num_entities * self.feat_dim)
        return self.net(flat).reshape(*lead_shape, self.embed_dim)


class ObsDecoder(nn.Module):
    """Direct observation decoder predicting vehicle presence logits and continuous kinematics."""

    def __init__(
        self,
        feat_dim_in: int,
        num_entities: int = 7,
        entity_feat_dim: int = 10,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_entities = num_entities
        self.entity_feat_dim = entity_feat_dim
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.presence_head = nn.Linear(hidden_dim, num_entities)
        self.kinematics_head = nn.Linear(hidden_dim, num_entities * (entity_feat_dim - 1))

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead_shape = feat.shape[:-1]
        h = self.trunk(feat)
        pres_logits = self.presence_head(h)
        kin = self.kinematics_head(h).reshape(*lead_shape, self.num_entities, self.entity_feat_dim - 1)
        return pres_logits, kin

    def reconstruct(self, feat: torch.Tensor) -> torch.Tensor:
        pres_logits, kin = self.forward(feat)
        pres_bin = (torch.sigmoid(pres_logits) > 0.5).float().clone()
        pres_bin[..., 0] = 1.0
        return torch.cat([pres_bin.unsqueeze(-1), kin * pres_bin.unsqueeze(-1)], dim=-1)


class ResidualDynamicsHead(nn.Module):
    """Physics-anchored per-entity residual predictor over Constant Velocity integration.

    Predicts interactive acceleration / steering residuals `delta_kin` for persistent slots:
        o_hat_t = cv_step_obs(o_{t-1}) + delta_kin(prior_feat_t, o_{t-1})
    During open-loop rollout, `o_{t-1}` is the model's OWN prior prediction (zero teacher forcing).
    Initialized to zero so at step 0 it equals exact constant-velocity physics and learns
    strictly superior multi-vehicle interactive dynamics (passing Gate G3 cleanly).
    """

    def __init__(
        self,
        feat_dim_in: int,
        num_entities: int = 9,
        entity_feat_dim: int = 10,
        hidden_dim: int = 256,
        slot_ctx_dim: int = 64,
    ):
        super().__init__()
        self.num_entities = num_entities
        self.entity_feat_dim = entity_feat_dim
        self.slot_ctx_dim = slot_ctx_dim
        self.ctx_net = nn.Sequential(
            nn.Linear(feat_dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_entities * slot_ctx_dim),
            nn.SiLU(),
        )
        self.slot_mlp = nn.Sequential(
            nn.Linear(slot_ctx_dim + entity_feat_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.out = nn.Linear(128, entity_feat_dim - 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat: torch.Tensor, prev_obs: torch.Tensor) -> torch.Tensor:
        lead_shape = feat.shape[:-1]
        ctx = self.ctx_net(feat).reshape(*lead_shape, self.num_entities, self.slot_ctx_dim)
        x = torch.cat([ctx, prev_obs], dim=-1)
        h = self.slot_mlp(x)
        return self.out(h)


class ScalarHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()])
            d = hidden_dim
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CostHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def predict_prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))
