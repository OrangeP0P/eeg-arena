"""Endpoint-aware geometry encoder used by MIND."""

from __future__ import annotations

import torch
from torch import nn


NUM_REGIONS = 8


class ElectrodeGeometryEncoder(nn.Module):
    """Encode center, directed A-B vector, bipolar flag, and region features."""

    def __init__(self, embed_dim: int, hidden_dim: int = 128, num_regions: int = 8):
        super().__init__()
        if num_regions != NUM_REGIONS:
            raise ValueError(f"MIND requires {NUM_REGIONS} regions")
        self.num_regions = int(num_regions)
        geometry_dim = 3 + 3 + 1 + 2 * self.num_regions
        self.net = nn.Sequential(
            nn.Linear(geometry_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(
        self,
        electrode_a_xyz: torch.Tensor,
        electrode_b_xyz: torch.Tensor,
        endpoint_b_valid: torch.Tensor,
        region_a_membership: torch.Tensor,
        region_b_membership: torch.Tensor,
    ) -> torch.Tensor:
        valid = endpoint_b_valid.bool().unsqueeze(-1)
        center = torch.where(
            valid,
            0.5 * (electrode_a_xyz + electrode_b_xyz),
            electrode_a_xyz,
        )
        vector = torch.where(
            valid,
            electrode_a_xyz - electrode_b_xyz,
            torch.zeros_like(electrode_a_xyz),
        )
        bipolar = valid.to(electrode_a_xyz.dtype)
        coverage = torch.where(
            valid,
            0.5 * (region_a_membership + region_b_membership),
            region_a_membership,
        )
        difference = torch.where(
            valid,
            region_a_membership - region_b_membership,
            torch.zeros_like(region_a_membership),
        )
        return self.net(torch.cat((center, vector, bipolar, coverage, difference), dim=-1))
