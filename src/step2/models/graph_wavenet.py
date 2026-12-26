"""Proposed model: Graph WaveNet with Adaptive Adjacency & non-crossing Day-Ahead P50/P90 head."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionGCN(nn.Module):
    """Bidirectional diffusion graph convolution over static + adaptive supports."""

    def __init__(self, c_in: int, c_out: int, n_supports: int, order: int = 2, dropout: float = 0.2):
        super().__init__()
        self.order = order
        self.dropout = dropout
        n_total = 1 + n_supports * order
        self.mlp = nn.Conv2d(c_in * n_total, c_out, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor, supports: List[torch.Tensor]) -> torch.Tensor:
        # x: (B, C, N, T)
        out = [x]
        for a in supports:
            x1 = torch.einsum("ncvl,vw->ncwl", x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x2 = torch.einsum("ncvl,vw->ncwl", x1, a)
                out.append(x2)
                x1 = x2
        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        return F.dropout(h, p=self.dropout, training=self.training)


class GraphWaveNetQuantile(nn.Module):
    """Graph WaveNet adapted for Day-Ahead (H=24) edge-level P50/P90 quantile forecasting.

    Key features:
    - Dilated causal gated TCN (receptive field = 191 >= lookback 168).
    - Static directed Line-Graph supports [P_fwd, P_bwd] + learned Adaptive Adjacency A_adp.
    - Future-known Day-Ahead covariate decoder (calendar, holidays, weather).
    - Weekly-anchor residual + Softplus spread guarantees P90 >= P50 structurally.
    """

    def __init__(
        self,
        P_fwd: np.ndarray,
        P_bwd: np.ndarray,
        num_edges: int = 95,
        in_features: int = 14,
        fut_features: int = 13,
        static_features: int = 5,
        horizon: int = 24,
        residual_channels: int = 48,
        dilation_channels: int = 48,
        skip_channels: int = 128,
        end_channels: int = 128,
        blocks: int = 2,
        dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 32),
        kernel_size: int = 2,
        gcn_order: int = 2,
        adp_dim: int = 16,
        dropout: float = 0.2,
        decoder_hidden: int = 32,
    ):
        super().__init__()
        self.num_edges = num_edges
        self.horizon = horizon
        self.kernel_size = kernel_size
        self.dilations = list(dilations)
        self.blocks = blocks
        self.receptive_field = 1 + (kernel_size - 1) * blocks * sum(dilations)

        self.register_buffer("P_fwd", torch.tensor(P_fwd, dtype=torch.float32))
        self.register_buffer("P_bwd", torch.tensor(P_bwd, dtype=torch.float32))

        # Adaptive adjacency learnable node embeddings E1, E2
        self.nodevec1 = nn.Parameter(torch.randn(num_edges, adp_dim) * 0.1)
        self.nodevec2 = nn.Parameter(torch.randn(adp_dim, num_edges) * 0.1)

        self.start_conv = nn.Conv2d(in_features, residual_channels, kernel_size=(1, 1))

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.gcn_layers = nn.ModuleList()
        self.layer_dilations: List[int] = []

        n_supports = 3  # [P_fwd, P_bwd, A_adp]
        for _ in range(blocks):
            for d in dilations:
                self.layer_dilations.append(d)
                self.filter_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, kernel_size=(1, kernel_size), dilation=(1, d))
                )
                self.gate_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, kernel_size=(1, kernel_size), dilation=(1, d))
                )
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1)))
                self.gcn_layers.append(
                    DiffusionGCN(dilation_channels, residual_channels, n_supports=n_supports, order=gcn_order, dropout=dropout)
                )
                self.bn_layers.append(nn.BatchNorm2d(residual_channels))

        # Summarize last causal step of skip tensor -> horizon latent representation
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.horizon_proj = nn.Linear(end_channels, horizon * decoder_hidden)
        self.decoder_hidden = decoder_hidden

        # Future-covariate-aware quantile head per (horizon, edge)
        dec_in = decoder_hidden + fut_features + static_features + 1
        self.q_head = nn.Sequential(
            nn.Conv2d(dec_in, 64, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(64, 32, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(32, 2, kernel_size=(1, 1)),
        )

    def get_adaptive_adjacency(self) -> torch.Tensor:
        # Compute in float32 for AMP numerical stability
        with torch.amp.autocast(device_type=self.nodevec1.device.type, enabled=False):
            logits = F.relu(torch.matmul(self.nodevec1.float(), self.nodevec2.float()))
            return F.softmax(logits, dim=1)

    def forward(
        self,
        x_hist: torch.Tensor,     # (B, L, N, F_in)
        x_fut: torch.Tensor,      # (B, H, F_fut)
        x_stat: torch.Tensor,     # (N, F_stat)
        y_anchor: torch.Tensor,   # (B, H, N) raw scale
        y_mean: torch.Tensor,     # (N,)
        y_std: torch.Tensor,      # (N,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, N, _ = x_hist.shape
        H = self.horizon

        # Rearrange to (B, F_in, N, L)
        x = x_hist.permute(0, 3, 2, 1).contiguous()
        x = self.start_conv(x)

        adp = self.get_adaptive_adjacency().to(x.dtype)
        supports = [self.P_fwd.to(x.dtype), self.P_bwd.to(x.dtype), adp]

        skip = None
        for d, f_conv, g_conv, s_conv, gcn, bn in zip(
            self.layer_dilations,
            self.filter_convs,
            self.gate_convs,
            self.skip_convs,
            self.gcn_layers,
            self.bn_layers,
        ):
            residual = x
            pad = (self.kernel_size - 1) * d
            x_pad = F.pad(x, (pad, 0, 0, 0))  # causal left-only padding along time
            filt = torch.tanh(f_conv(x_pad))
            gate = torch.sigmoid(g_conv(x_pad))
            z = filt * gate

            # Exact mathematical optimization: skip_conv is 1x1 and decoder only uses last step (-1),
            # cutting skip activation VRAM & compute by 168x with ZERO change to output/gradients!
            s = s_conv(z[:, :, :, -1:])
            skip = s if skip is None else (skip + s)

            z = gcn(z, supports)
            x = bn(z + residual)

        # Last causal time step summarizes full 168-hour receptive field
        h_end = F.relu(self.end_conv_1(F.relu(skip)))                 # (B, end_ch, N, 1)
        h_end = h_end.squeeze(-1).permute(0, 2, 1)                   # (B, N, end_ch)

        h_lat = self.horizon_proj(h_end).reshape(B, N, H, self.decoder_hidden)
        h_lat = h_lat.permute(0, 3, 1, 2)  # (B, dec_h, N, H)

        fut_map = x_fut.permute(0, 2, 1).unsqueeze(2).expand(B, -1, N, H)   # (B, F_fut, N, H)
        stat_map = x_stat.T.unsqueeze(0).unsqueeze(-1).expand(B, -1, N, H)  # (B, F_stat, N, H)
        anchor_s = ((y_anchor - y_mean.view(1, 1, N)) / y_std.view(1, 1, N)).permute(0, 2, 1).unsqueeze(1)  # (B, 1, N, H)

        dec_in = torch.cat([h_lat, fut_map, stat_map, anchor_s], dim=1)
        out = self.q_head(dec_in)  # (B, 2, N, H)

        delta_p50 = out[:, 0].permute(0, 2, 1)             # (B, H, N)
        spread_scaled = F.softplus(out[:, 1].permute(0, 2, 1))

        scale = y_std.view(1, 1, N)
        p50 = y_anchor + delta_p50 * scale
        p90 = p50 + spread_scaled * scale
        return p50, p90
