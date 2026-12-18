"""Unified EEG-Arena fine-tuning wrapper for MIND."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

from ..config import DEFAULT_CHECKPOINT, MINDConfig
from .backbone import RMSNorm
from .coordinates import resolve_geometry
from .encoder import MINDEncoder


class Model(nn.Module):
    """MIND encoder plus a downstream query-attention classifier."""

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.num_channels = int(getattr(params, "num_channels", 0))
        if self.num_channels <= 0:
            raise ValueError("MIND requires data-loader populated num_channels")

        channel_names = list(getattr(params, "ch_names", ()) or ())
        if len(channel_names) != self.num_channels:
            raise ValueError(
                f"MIND expected {self.num_channels} channel names, got {len(channel_names)}"
            )
        geometry = resolve_geometry(
            channel_names,
            getattr(params, "channel_system", None),
            registry_path=getattr(params, "mindx_coordinate_registry", None),
            region_temperature=float(getattr(params, "mindx_region_temperature", 0.35)),
        )
        self.register_buffer("electrode_a_xyz", geometry.electrode_a_xyz, persistent=False)
        self.register_buffer("electrode_b_xyz", geometry.electrode_b_xyz, persistent=False)
        self.register_buffer("endpoint_b_valid", geometry.endpoint_b_valid, persistent=False)
        self.register_buffer("region_a_membership", geometry.region_a_membership, persistent=False)
        self.register_buffer("region_b_membership", geometry.region_b_membership, persistent=False)
        self.channel_sources = geometry.channel_sources
        self.coordinate_registry_version = geometry.registry_version

        foundation_dir = getattr(params, "foundation_dir", None)
        variant = getattr(params, "variant", None)
        if variant is None and foundation_dir:
            # Older runs may specify just the checkpoint filename.
            filename = Path(foundation_dir).name
            for name, info in MINDConfig.WEIGHT_VARIANTS.items():
                if info["file"] == filename:
                    variant = name
                    break
        self.variant = variant or MINDConfig.DEFAULT_VARIANT
        if self.variant not in MINDConfig.WEIGHT_VARIANTS:
            raise ValueError(f"Unknown MIND variant: {self.variant!r}")
        spec = MINDConfig.WEIGHT_VARIANTS[self.variant]
        self.backbone = MINDEncoder(**spec["encoder"])
        self.embed_dim = self.backbone.embed_dim
        self.cls_query_token = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.pooling = str(getattr(params, "mindx_pooling", "last"))
        self.classifier = nn.Sequential(
            RMSNorm(self.embed_dim),
            nn.Dropout(float(getattr(params, "dropout", 0.1))),
            nn.Linear(self.embed_dim, int(getattr(params, "num_of_classes", 2))),
        )

        if getattr(params, "use_pretrained_weights", True):
            checkpoint_path = self._resolve_checkpoint_path(foundation_dir, spec["file"])
            self._load_pretrained(checkpoint_path)

        if getattr(params, "frozen", False):
            self.freeze_backbone()

        bipolar_count = int(self.endpoint_b_valid.sum().item())
        print(
            "[MIND] Resolved "
            f"{self.num_channels} channels ({bipolar_count} bipolar) with "
            f"common-head registry v{self.coordinate_registry_version}"
        )

    @staticmethod
    def _resolve_checkpoint_path(value: str | os.PathLike | None, filename: str) -> Path:
        if not value or value == DEFAULT_CHECKPOINT:
            value = Path(MINDConfig.WEIGHTS_DIR) / filename
        path = Path(value).expanduser()
        if path.is_dir():
            candidate = path / filename
            path = candidate if candidate.is_file() else path / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"MIND checkpoint not found: {path.resolve()}")
        return path.resolve()

    @staticmethod
    def _checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(path), device="cpu")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise TypeError(f"MIND checkpoint must be a mapping, got {type(payload).__name__}")
        for key in ("model", "state_dict", "model_state_dict"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                return nested
        return payload

    def _load_pretrained(self, path: Path) -> None:
        state = self._checkpoint_state(path)
        normalized = {
            key.removeprefix("module."): value
            for key, value in state.items()
            if isinstance(value, torch.Tensor)
        }
        encoder_state = {
            key.removeprefix("encoder."): value
            for key, value in normalized.items()
            if key.startswith("encoder.")
        }
        if not encoder_state:
            encoder_keys = set(self.backbone.state_dict())
            encoder_state = {
                key: value for key, value in normalized.items() if key in encoder_keys
            }
        self.backbone.load_state_dict(encoder_state, strict=True)

        query = normalized.get("cls_query_token")
        if query is not None:
            if query.shape != self.cls_query_token.shape:
                raise ValueError(
                    "MIND cls_query_token shape mismatch: "
                    f"checkpoint={tuple(query.shape)}, model={tuple(self.cls_query_token.shape)}"
                )
            self.cls_query_token.data.copy_(query)
        print(
            f"[MIND] Loaded {len(encoder_state)} encoder tensors"
            f"{' and cls_query_token' if query is not None else ''} from {path}"
        )

    def _geometry(self) -> dict[str, torch.Tensor]:
        return {
            "electrode_a_xyz": self.electrode_a_xyz,
            "electrode_b_xyz": self.electrode_b_xyz,
            "endpoint_b_valid": self.endpoint_b_valid,
            "region_a_membership": self.region_a_membership,
            "region_b_membership": self.region_b_membership,
        }

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"MIND expects raw [B,C,T] input, got {tuple(x.shape)}")
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"MIND geometry has {self.num_channels} channels, input has {x.shape[1]}"
            )
        tokens = self.backbone(eeg=x, return_output=False, **self._geometry())
        if self.pooling == "last_avg":
            return tokens.mean(dim=1)
        query = self.cls_query_token.expand(tokens.shape[0], -1, -1)
        scores = torch.matmul(query, tokens.transpose(-1, -2)) / (self.embed_dim**0.5)
        return torch.matmul(torch.softmax(scores, dim=-1), tokens).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.cls_query_token.requires_grad = True
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True
        print("[MIND] Encoder frozen; query token and classifier remain trainable")

    def get_param_groups(self):
        encoder_scale = float(getattr(self.params, "encoder_lr_scale", 1.0))
        classifier_scale = float(getattr(self.params, "classifier_lr_scale", 1.0))
        return [
            {"params": list(self.backbone.parameters()), "lr_scale": encoder_scale},
            {
                "params": [self.cls_query_token, *self.classifier.parameters()],
                "lr_scale": classifier_scale,
            },
        ]
