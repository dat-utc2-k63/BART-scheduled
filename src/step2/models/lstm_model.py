"""Baseline 3: Shared-weight Multi-Horizon LSTM with non-crossing P50/P90 quantile head."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHorizonLSTM(nn.Module):
    """Per-edge temporal LSTM (no graph convolution) predicting Day-Ahead P50 & P90.

    Uses weekly-anchor residual parameterization + Softplus spread to guarantee P90 >= P50.
    """

    def __init__(
        self,
        num_edges: int = 95,
        in_features: int = 14,       # 1 (Y_scaled) + 13 (X_dyn_scaled)
        fut_features: int = 13,
        static_features: int = 5,
        horizon: int = 24,
        hidden_size: int = 64,
        num_layers: int = 2,
        edge_emb_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_edges = num_edges
        self.horizon = horizon
        self.edge_emb = nn.Embedding(num_edges, edge_emb_dim)

        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Fuse final hidden state + edge embedding + static edge + future covariates + anchor
        dec_in = hidden_size + edge_emb_dim + static_features + fut_features + 1
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),  # [delta_p50_scaled, raw_spread_scaled]
        )

    def forward(
        self,
        x_hist: torch.Tensor,     # (B, L, N, F_in)
        x_fut: torch.Tensor,      # (B, H, F_fut)
        x_stat: torch.Tensor,     # (N, F_stat)
        y_anchor: torch.Tensor,   # (B, H, N) raw scale
        y_mean: torch.Tensor,     # (N,)
        y_std: torch.Tensor,      # (N,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, N, F_in = x_hist.shape
        H = self.horizon

        # Run shared-weight LSTM independently per edge: (B*N, L, F_in)
        seq = x_hist.permute(0, 2, 1, 3).reshape(B * N, L, F_in)
        _, (h_n, _) = self.lstm(seq)
        h_last = h_n[-1].reshape(B, N, -1)  # (B, N, hidden)

        # Broadcast representations across horizon H=24
        h_rep = h_last.unsqueeze(1).expand(B, H, N, -1)
        e_idx = torch.arange(N, device=x_hist.device)
        e_emb = self.edge_emb(e_idx).view(1, 1, N, -1).expand(B, H, N, -1)
        stat_rep = x_stat.view(1, 1, N, -1).expand(B, H, N, -1)
        fut_rep = x_fut.unsqueeze(2).expand(B, H, N, -1)
        anchor_scaled = ((y_anchor - y_mean.view(1, 1, N)) / y_std.view(1, 1, N)).unsqueeze(-1)

        dec_x = torch.cat([h_rep, e_emb, stat_rep, fut_rep, anchor_scaled], dim=-1)
        out = self.decoder(dec_x)  # (B, H, N, 2)

        delta_p50 = out[..., 0]
        spread_scaled = F.softplus(out[..., 1])

        scale = y_std.view(1, 1, N)
        p50 = y_anchor + delta_p50 * scale
        p90 = p50 + spread_scaled * scale
        return p50, p90
