"""MIND encoder with endpoint geometry and temporal RoPE."""

from __future__ import annotations

import torch
from einops import rearrange
from torch import nn

from .backbone import TransformerBackbone
from .geometry import ElectrodeGeometryEncoder


ARCHITECTURE_VERSION = "mindx_v02"


class MINDEncoder(nn.Module):
    architecture_version = ARCHITECTURE_VERSION

    def __init__(
        self,
        *,
        embed_dim: int = 512,
        depth: int = 22,
        heads: int = 8,
        head_dim: int = 64,
        mlp_dim_ratio: float = 2.66,
        patch_size: int = 200,
        patch_overlap: int = 20,
        sampling_rate: float = 200.0,
        geometry_hidden_dim: int = 128,
        num_regions: int = 8,
        rope_base: float = 10000.0,
        rotary_fraction: float = 1.0,
    ):
        super().__init__()
        self.transformer = TransformerBackbone(
            dim=embed_dim,
            depth=depth,
            heads=heads,
            head_dim=head_dim,
            mlp_dim=int(embed_dim * mlp_dim_ratio),
            geglu=True,
            rope_base=rope_base,
            rotary_fraction=rotary_fraction,
        )
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.overlap_size = int(patch_overlap)
        self.patch_stride = self.patch_size - self.overlap_size
        self.sampling_rate = float(sampling_rate)
        if self.patch_stride <= 0:
            raise ValueError("patch overlap must be smaller than patch size")
        self.to_patch_embedding = nn.Sequential(nn.Linear(self.patch_size, self.embed_dim))
        self.geometry_encoder = ElectrodeGeometryEncoder(
            embed_dim=self.embed_dim,
            hidden_dim=geometry_hidden_dim,
            num_regions=num_regions,
        )

    @staticmethod
    def _batched(tensor: torch.Tensor, batch_size: int, trailing: int, name: str):
        if tensor.ndim == 2 and tensor.shape[-1] == trailing:
            tensor = tensor.unsqueeze(0).expand(batch_size, -1, -1)
        if tensor.ndim != 3 or tensor.shape[0] != batch_size or tensor.shape[-1] != trailing:
            raise ValueError(f"{name} must have shape [B,C,{trailing}] or [C,{trailing}]")
        return tensor

    @staticmethod
    def _batched_valid(tensor: torch.Tensor, batch_size: int):
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0).expand(batch_size, -1)
        if tensor.ndim != 2 or tensor.shape[0] != batch_size:
            raise ValueError("endpoint_b_valid must have shape [B,C] or [C]")
        return tensor.bool()

    def tokenize(
        self,
        eeg: torch.Tensor,
        electrode_a_xyz: torch.Tensor,
        electrode_b_xyz: torch.Tensor,
        endpoint_b_valid: torch.Tensor,
        region_a_membership: torch.Tensor,
        region_b_membership: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eeg = eeg.float()
        if eeg.ndim != 3:
            raise ValueError(f"MIND expects [B,C,T], got {tuple(eeg.shape)}")
        if eeg.shape[-1] < self.patch_size:
            raise ValueError(
                f"MIND needs at least {self.patch_size} time samples, got {eeg.shape[-1]}"
            )
        patches = eeg.unfold(2, self.patch_size, self.patch_stride)
        batch_size, channels, num_patches, _ = patches.shape
        a = self._batched(electrode_a_xyz, batch_size, 3, "electrode_a_xyz")
        b = self._batched(electrode_b_xyz, batch_size, 3, "electrode_b_xyz")
        valid = self._batched_valid(endpoint_b_valid, batch_size)
        region_a = self._batched(region_a_membership, batch_size, 8, "region_a_membership")
        region_b = self._batched(region_b_membership, batch_size, 8, "region_b_membership")
        spatial = self.geometry_encoder(a, b, valid, region_a, region_b)
        tokens = rearrange(
            self.to_patch_embedding(patches) + spatial.unsqueeze(2),
            "b c t d -> b (c t) d",
        )
        times = (
            torch.arange(num_patches, device=eeg.device, dtype=torch.float32)
            * self.patch_stride
            / self.sampling_rate
        )
        times = times.view(1, 1, num_patches).expand(batch_size, channels, -1)
        return tokens, times.reshape(batch_size, channels * num_patches)

    def forward(
        self,
        eeg: torch.Tensor,
        electrode_a_xyz: torch.Tensor,
        electrode_b_xyz: torch.Tensor,
        endpoint_b_valid: torch.Tensor,
        region_a_membership: torch.Tensor,
        region_b_membership: torch.Tensor,
        return_output: bool = False,
    ):
        tokens, times = self.tokenize(
            eeg,
            electrode_a_xyz,
            electrode_b_xyz,
            endpoint_b_valid,
            region_a_membership,
            region_b_membership,
        )
        return self.transformer(tokens, return_output, time_positions=times)
