"""EEG-Arena adapter for the official BrainPro-base implementation."""
from __future__ import annotations

import os
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .brainpro import BrainPro


_LEGACY_CHANNELS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def _brainpro_channel_name(name: str) -> str:
    """Map common EEGUnity labels and bipolar derivations to BrainPro names."""
    cleaned = str(name).strip().upper()
    cleaned = re.sub(r"^EEG[\s:_-]*", "", cleaned)
    cleaned = re.sub(r"\s+", "", cleaned)
    # BrainPro has monopolar spatial tokens. For a bipolar derivation, use the
    # active (first) electrode as its spatial identity while retaining its data.
    cleaned = re.split(r"[-/:]", cleaned, maxsplit=1)[0]
    cleaned = re.sub(r"(?:REF|LE|AVG)$", "", cleaned)
    return _LEGACY_CHANNELS.get(cleaned, cleaned)


class Model(nn.Module):
    """BrainPro classifier accepting arbitrary-length raw EEG at 200 Hz."""

    def __init__(self, params):
        super().__init__()
        self.params = params
        self._eval_feature_cache = None
        names = getattr(params, "ch_names", None)
        if not names:
            raise ValueError("BrainPro requires dataset channel names (params.ch_names).")
        self.channel_names = [_brainpro_channel_name(name) for name in names]
        self.samples = int(getattr(params, "samples", 2000))
        self.backbone_micro_batch = int(getattr(params, "brainpro_micro_batch", 64))
        if self.backbone_micro_batch < 1:
            raise ValueError("brainpro_micro_batch must be positive")
        # The released model supports at most ten seconds and requires 20-sample
        # token alignment. Longer epochs are evaluated as padded 10-second chunks.
        self.segment_samples = min(2000, max(20, ((min(self.samples, 2000) + 19) // 20) * 20))

        use_pretrained = bool(getattr(params, "use_pretrained_weights", True))
        checkpoint = None
        if use_pretrained:
            checkpoint = os.path.abspath(
                getattr(params, "foundation_dir", "./models/Weights/BrainPro/brainpro-base.pth")
            )
            if not os.path.isfile(checkpoint):
                raise FileNotFoundError(f"BrainPro checkpoint not found: {checkpoint}")

        self.backbone = BrainPro(
            channel_names=self.channel_names,
            n_times=self.segment_samples,
            n_classes=int(getattr(params, "num_of_classes", 2)),
            branch=int(getattr(params, "brainpro_branch", 2)),
            mode="mean",
            hidden_factor=int(getattr(params, "hidden_factor", 1)),
            dropout=float(getattr(params, "dropout", 0.1)),
            checkpoint=checkpoint,
            checkpoint_kind="pretrained",
            linear_head=True,
            freeze_encoders=False,
        )
        # In mean mode, shared and process-conditioned features are concatenated
        # into a stable 128-dimensional representation.
        self.backbone.classifier = nn.Identity()
        feature_dim = 128
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(float(getattr(params, "dropout", 0.1))),
            nn.Linear(feature_dim, int(getattr(params, "num_of_classes", 2))),
        )

        if getattr(params, "frozen", False):
            self.freeze_backbone()

    def _segments(self, x):
        if x.ndim != 3:
            raise ValueError(f"BrainPro expected [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != len(self.channel_names):
            raise ValueError(
                f"BrainPro expected {len(self.channel_names)} channels, got {x.shape[1]}"
            )
        n_segments = max(1, (x.shape[-1] + self.segment_samples - 1) // self.segment_samples)
        padded = n_segments * self.segment_samples - x.shape[-1]
        if padded:
            x = F.pad(x, (0, padded))
        return x.reshape(x.shape[0], x.shape[1], n_segments, self.segment_samples).permute(0, 2, 1, 3)

    def _compute_features(self, x):
        segments = self._segments(x)
        batch, count, _channels, _samples = segments.shape
        segment_features = []
        use_checkpoint = (
            self.training
            and torch.is_grad_enabled()
            and any(parameter.requires_grad for parameter in self.backbone.parameters())
        )
        for segment_idx in range(count):
            micro_features = []
            for start in range(0, batch, self.backbone_micro_batch):
                micro = segments[start:start + self.backbone_micro_batch, segment_idx]
                if use_checkpoint:
                    encoded = checkpoint(self.backbone, micro, use_reentrant=False)
                else:
                    encoded = self.backbone(micro)
                micro_features.append(encoded)
            segment_features.append(torch.cat(micro_features, dim=0))
        return torch.stack(segment_features, dim=1).mean(dim=1)

    def extract_features(self, x):
        cached = self._eval_feature_cache
        if cached is not None and cached[0] is x:
            self._eval_feature_cache = None
            return cached[1]
        self._eval_feature_cache = None
        return self._compute_features(x)

    def forward(self, x):
        self._eval_feature_cache = None
        features = self._compute_features(x)
        if not self.training and not torch.is_grad_enabled():
            # EEG-Arena's evaluator requests logits and features consecutively
            # for the same batch.  Reuse this no-grad result rather than
            # running the complete encoder twice.
            self._eval_feature_cache = (x, features)
        return self.classifier(features)

    def freeze_backbone(self):
        self.backbone.requires_grad_(False)

    def get_param_groups(self):
        return [
            {
                "params": list(self.backbone.parameters()),
                "lr_scale": float(getattr(self.params, "encoder_lr_scale", 1.0)),
            },
            {
                "params": list(self.classifier.parameters()),
                "lr_scale": float(getattr(self.params, "classifier_lr_scale", 1.0)),
            },
        ]
