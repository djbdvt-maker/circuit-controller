"""Permutation-invariant transformer encoder controller (trained from scratch).

Design rules (PROJECT_BRIEF.md Phase 2):
- Zero pretrained weights; no fixed positional encoding; no raw head index.
- Token = linear embedding of Phase 0 features + probe state (is_probed, measured_effect)
  + remaining budget fraction + normalized layer-step cost.
- Two heads:
  1. policy_head: scalar logit per component (masks already-probed components)
  2. value_head: predicts SIGNED effect; |effect| is taken only afterwards for ranking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ControllerConfig:
    """Hyperparameters controlling model size (~25k / ~100k / ~300k+)."""

    in_dim: int = 12
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    use_atp: bool = True
    use_history: bool = True


def build_token_features(
    base_features: np.ndarray,
    probed: np.ndarray,
    measured: np.ndarray,
    layer_step_costs: np.ndarray,
    n_layers: int,
    remaining_budget_frac: float,
    use_atp: bool = True,
    use_history: bool = True,
) -> np.ndarray:
    """Construct (n_components, 12) input tensor for the controller.

    Columns:
      0..7 : Phase 0 features ['atp_mean', 'atp_std', 'act_diff_norm_z', 'act_cosine_sim',
                               'dla_z', 'attn_entropy', 'layer_depth', 'is_mlp']
      8    : is_probed (0.0 or 1.0)
      9    : measured_effect (signed; 0.0 if unprobed)
      10   : remaining_budget_frac (broadcast scalar)
      11   : normalized layer-step cost = (n_layers - L) / n_layers
    """
    n = base_features.shape[0]
    feats = base_features.astype(np.float32, copy=True)
    if not use_atp:
        # Zero out atp_mean (col 0) and atp_std (col 1) for ablation
        feats[:, 0] = 0.0
        feats[:, 1] = 0.0

    is_probed = probed.astype(np.float32) if use_history else np.zeros(n, dtype=np.float32)
    meas = measured.astype(np.float32) if use_history else np.zeros(n, dtype=np.float32)
    rem = np.full(n, float(remaining_budget_frac), dtype=np.float32)
    norm_cost = (layer_step_costs.astype(np.float32) / float(max(n_layers, 1)))

    return np.concatenate(
        [
            feats,
            is_probed[:, None],
            meas[:, None],
            rem[:, None],
            norm_cost[:, None],
        ],
        axis=-1,
    ).astype(np.float32)


class CircuitController(nn.Module):
    """Permutation-invariant transformer encoder over variable-length component sets."""

    def __init__(self, cfg: ControllerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Sequential(
            nn.Linear(cfg.in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.policy_head = nn.Linear(cfg.d_model, 1)
        self.effect_head = nn.Linear(cfg.d_model, 1)

    def forward(
        self,
        x: torch.Tensor,
        probed_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (batch, n_components, in_dim)
            probed_mask: (batch, n_components) bool tensor where True = already probed (masked out).

        Returns:
            logits: (batch, n_components) unnormalized next-probe logits (-inf where probed)
            pred_signed: (batch, n_components) predicted SIGNED effect
        """
        h = self.input_proj(x)
        h = self.encoder(h)
        h = self.final_norm(h)
        logits = self.policy_head(h).squeeze(-1)
        pred_signed = self.effect_head(h).squeeze(-1)
        if probed_mask is not None:
            logits = logits.masked_fill(probed_mask, -1e9)
        return logits, pred_signed

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
