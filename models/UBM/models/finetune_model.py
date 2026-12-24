"""EEG-Arena classifier on top of Meta's released UBM EEG encoder."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import mne
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .runtime import load_ubm_encoder


_LEGACY = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def _electrode_name(name: str) -> str:
    name = re.sub(r"^EEG[\s:_-]*", "", str(name).strip(), flags=re.I)
    name = re.split(r"[-/:]", name, maxsplit=1)[0]
    name = re.sub(r"(?:REF|LE|AVG)$", "", name, flags=re.I)
    name = re.sub(r"\s+", "", name).upper()
    return _LEGACY.get(name, name)


def _mni_positions(channel_names: list[str]) -> torch.Tensor:
    montage = mne.channels.make_standard_montage("colin27_1005")
    known = {name.upper(): pos for name, pos in montage.get_positions()["ch_pos"].items()}
    transform_path = Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
    head_to_mni = np.asarray(mne.read_trans(transform_path)["trans"])
    native_to_head = np.asarray(mne.channels.compute_native_head_t(montage)["trans"])
    native_to_mni = head_to_mni @ native_to_head
    rows = []
    for name in channel_names:
        head = known.get(_electrode_name(name))
        if head is None:
            rows.append(np.full(3, -0.1, dtype=np.float32))
        else:
            rows.append((native_to_mni @ np.r_[head, 1.0])[:3].astype(np.float32))
    positions = np.stack(rows)
    if np.all(positions == -0.1):
        # NeuralSet's unknown_recordings=True encodes an entirely unknown montage
        # as position zero rather than dropping all channels as padding.
        positions[:] = 0
    return torch.from_numpy(positions)


class Model(nn.Module):
    """Full fine-tuning or linear probing with window-mean token pooling."""

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.variant = str(getattr(params, "variant", "base") or "base")
        if self.variant not in {"xtiny", "tiny", "small", "base"}:
            raise ValueError(f"Unsupported released UBM size: {self.variant}")
        names = getattr(params, "ch_names", None)
        if not names:
            raise ValueError("UBM requires params.ch_names")
        self.register_buffer("positions", _mni_positions(list(names)), persistent=False)
        self.samples = int(getattr(params, "samples", 1600))
        self.segment_samples = 1600  # official 8-second EEG windows at 200 Hz
        root = Path(getattr(params, "foundation_dir", "./models/Weights/UBM"))
        folder = root if (root / "config.json").is_file() else root / self.variant
        if not (folder / "config.json").is_file():
            raise FileNotFoundError(f"UBM config not found in {folder}")
        if not (folder / "model.safetensors").is_file():
            raise FileNotFoundError(f"UBM checkpoint not found in {folder}")
        if not bool(getattr(params, "use_pretrained_weights", True)):
            raise ValueError("UBM adapter requires the released checkpoint")

        try:
            self.backbone = load_ubm_encoder(folder)
        except ImportError as exc:
            raise ImportError("UBM requires the official universal-brain/neuraltrain runtime") from exc
        self.backbone.max_batch_patches = int(getattr(params, "ubm_max_batch_patches", 2048))
        max_batch_size = getattr(params, "ubm_max_batch_size", None)
        if max_batch_size is None:
            max_batch_size = 2 if self.variant == "base" else 4 if self.variant == "small" else 8
        self.backbone.max_batch_size = int(max_batch_size)
        with (folder / "config.json").open(encoding="utf-8") as handle:
            feature_dim = int(json.load(handle)["brain_model_config"]["encoder_dim"])
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(float(getattr(params, "dropout", 0.1))),
            nn.Linear(feature_dim, int(getattr(params, "num_of_classes", 2))),
        )
        self._eval_feature_cache = None
        self._backbone_frozen = False
        if getattr(params, "frozen", False):
            self.freeze_backbone()

    def train(self, mode: bool = True):
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def _compute_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != len(self.positions):
            raise ValueError(f"UBM expected [B, {len(self.positions)}, T], got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("UBM input contains NaN or infinity")
        if x.shape[-1] < 1:
            raise ValueError("UBM requires at least one EEG sample")
        windows = (x.shape[-1] + self.segment_samples - 1) // self.segment_samples
        features = []
        for index in range(windows):
            segment = x[:, :, index * self.segment_samples:(index + 1) * self.segment_samples]
            # UBM tokenizes 100 samples at a time.  Keep short epochs short;
            # only the final incomplete patch needs zero padding.
            padding = (-segment.shape[-1]) % 100
            if padding:
                segment = F.pad(segment, (0, padding))
            positions = self.positions.unsqueeze(0).expand(segment.shape[0], -1, -1)
            tokens = self.backbone(segment, positions)
            time_tokens = tokens.shape[1] // len(self.positions)
            if time_tokens * len(self.positions) != tokens.shape[1]:
                raise RuntimeError(f"Unexpected UBM token shape: {tuple(tokens.shape)}")
            valid_channels = ~self.positions.eq(-0.1).all(dim=-1)
            valid_tokens = valid_channels.repeat_interleave(time_tokens)
            features.append(tokens[:, valid_tokens].mean(dim=1))
        return torch.stack(features, dim=1).mean(dim=1)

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
            self._eval_feature_cache = (x, features)
        return self.classifier(features)

    def freeze_backbone(self):
        self.backbone.requires_grad_(False)
        self._backbone_frozen = True
        self.backbone.eval()

    def get_param_groups(self):
        return [
            {"params": list(self.backbone.parameters()), "lr_scale": float(getattr(self.params, "encoder_lr_scale", 1.0))},
            {"params": list(self.classifier.parameters()), "lr_scale": float(getattr(self.params, "classifier_lr_scale", 1.0))},
        ]
