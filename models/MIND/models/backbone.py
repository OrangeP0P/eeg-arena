"""MIND transformer backbone with physical-time rotary attention."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values, gates = x.chunk(2, dim=-1)
        return F.gelu(gates) * values


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return normalized.float().type_as(x) * self.weight


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, geglu: bool):
        super().__init__()
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, hidden_dim * 2 if geglu else hidden_dim, bias=False),
            GEGLU() if geglu else nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalRoPE(nn.Module):
    """Apply rotary encoding using patch time in seconds."""

    def __init__(self, head_dim: int, base: float = 10000.0, rotary_fraction: float = 1.0):
        super().__init__()
        if not 0 < rotary_fraction <= 1:
            raise ValueError("rotary_fraction must be in (0, 1]")
        rotary_dim = int(head_dim * rotary_fraction)
        rotary_dim -= rotary_dim % 2
        if rotary_dim < 2:
            raise ValueError("rotary dimension must contain at least one pair")

        self.rotary_dim = rotary_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    @staticmethod
    def _rotate(x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
        pairs = x.unflatten(-1, (-1, 2))
        even, odd = pairs.unbind(dim=-1)
        return torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine),
            dim=-1,
        ).flatten(-2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        time_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if time_positions.ndim == 1:
            time_positions = time_positions.unsqueeze(0).expand(query.shape[0], -1)
        if time_positions.shape != (query.shape[0], query.shape[-2]):
            raise ValueError("time_positions must have shape [B, N]")

        phase = torch.einsum("bn,d->bnd", time_positions.float(), self.inv_freq.float())
        cosine = phase.cos().unsqueeze(1).to(query.dtype)
        sine = phase.sin().unsqueeze(1).to(query.dtype)
        query_rot, query_pass = query[..., : self.rotary_dim], query[..., self.rotary_dim :]
        key_rot, key_pass = key[..., : self.rotary_dim], key[..., self.rotary_dim :]
        return (
            torch.cat((self._rotate(query_rot, cosine, sine), query_pass), dim=-1),
            torch.cat((self._rotate(key_rot, cosine, sine), key_pass), dim=-1),
        )


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        head_dim: int = 64,
        rope_base: float = 10000.0,
        rotary_fraction: float = 1.0,
    ):
        super().__init__()
        inner_dim = head_dim * heads
        self.heads = heads
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.rope = TemporalRoPE(
            head_dim,
            base=rope_base,
            rotary_fraction=rotary_fraction,
        )

    def _qkv(
        self,
        x: torch.Tensor,
        time_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query, key, value = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        query, key, value = (
            rearrange(tensor, "b n (h d) -> b h n d", h=self.heads)
            for tensor in (query, key, value)
        )
        query, key = self.rope(query, key, time_positions)
        return query, key, value

    def forward(self, x: torch.Tensor, time_positions: torch.Tensor) -> torch.Tensor:
        query, key, value = self._qkv(x, time_positions)
        with sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        ):
            output = F.scaled_dot_product_attention(query, key, value)
        return self.to_out(rearrange(output, "b h n d -> b n (h d)"))


class TransformerBackbone(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        head_dim: int,
        mlp_dim: int,
        geglu: bool,
        rope_base: float = 10000.0,
        rotary_fraction: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(
                            dim,
                            heads=heads,
                            head_dim=head_dim,
                            rope_base=rope_base,
                            rotary_fraction=rotary_fraction,
                        ),
                        FeedForward(dim, mlp_dim, geglu),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        return_out_layers: bool = False,
        time_positions: torch.Tensor | None = None,
    ) -> list[torch.Tensor] | torch.Tensor:
        if time_positions is None:
            raise ValueError("MIND requires physical time positions")
        outputs: list[torch.Tensor] = [x] if return_out_layers else []
        for attention, feed_forward in self.layers:
            x = attention(x, time_positions=time_positions) + x
            x = feed_forward(x) + x
            if return_out_layers:
                outputs.append(x)
        return outputs if return_out_layers else x
