"""EEG-Arena adapter for the official MENDR classifier."""
from __future__ import annotations

import os

import torch
from torch import nn

from .backbone import MENDRClassifier, load_pretrained_encoder


class Model(nn.Module):
    """MENDR fine-tuning model accepting raw EEG ``[B, C, T]`` at 200 Hz."""

    def __init__(self, params):
        super().__init__()
        self.params = params
        self._eval_feature_cache = None
        self.backbone = MENDRClassifier(
            in_channels=int(getattr(params, "num_channels", 1)),
            num_classes=int(getattr(params, "num_of_classes", 2)),
            d_spatial=int(getattr(params, "d_spatial", 32)),
            n_filters=int(getattr(params, "n_filters", 4)),
            sfreq=int(getattr(params, "sampling_rate", 200)),
            window_samples=int(getattr(params, "window_samples", 64)),
            stride_samples=int(getattr(params, "stride_samples", 32)),
            d_model=int(getattr(params, "d_model", 128)),
            n_heads=int(getattr(params, "n_heads", 4)),
            n_transformer_layers=int(getattr(params, "n_transformer_layers", 4)),
            d_temporal=int(getattr(params, "d_temporal", 64)),
            temporal_kernel=int(getattr(params, "temporal_kernel", 15)),
            n_temporal_layers=int(getattr(params, "n_temporal_layers", 2)),
            dropout=float(getattr(params, "dropout", 0.1)),
            ca_d_key=int(getattr(params, "ca_d_key", 64)),
            ca_n_heads=int(getattr(params, "ca_n_heads", 4)),
            temporal_version=int(getattr(params, "temporal_version", 1)),
            n_temporal_windows=int(getattr(params, "n_temporal_windows", 8)),
        )

        if getattr(params, "use_pretrained_weights", True):
            checkpoint = os.path.abspath(
                getattr(params, "foundation_dir", "./models/Weights/MENDR/pretrained.pth")
            )
            if not os.path.isfile(checkpoint):
                raise FileNotFoundError(f"MENDR checkpoint not found: {checkpoint}")
            loaded, skipped, modules = load_pretrained_encoder(
                self.backbone,
                checkpoint,
                device="cpu",
                # The released projection is channel-count agnostic. Keeping it is
                # essential for a meaningful frozen-backbone evaluation.
                skip_spatial_proj=not bool(getattr(params, "load_spatial_projection", True)),
            )
            if not loaded:
                raise RuntimeError(f"No compatible MENDR encoder tensors found in {checkpoint}")
            print(
                f"[MENDR] Loaded {len(loaded)} tensors from {checkpoint}; "
                f"modules={modules}; skipped={len(skipped)}"
            )

        if getattr(params, "frozen", False):
            self.freeze_backbone()

    @property
    def classifier(self):
        return self.backbone.classifier

    def extract_features(self, x):
        cached = self._eval_feature_cache
        if cached is not None and cached[0] is x:
            self._eval_feature_cache = None
            return cached[1]
        self._eval_feature_cache = None
        return self.backbone.forward_features(x)

    def forward(self, x):
        self._eval_feature_cache = None
        features = self.backbone.forward_features(x)
        if not self.training and not torch.is_grad_enabled():
            # EEG-Arena's evaluator requests logits and features consecutively
            # for the same batch.  Reuse this no-grad result rather than
            # running the complete encoder twice.
            self._eval_feature_cache = (x, features)
        return self.backbone.classifier(features)

    def freeze_backbone(self):
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = name.startswith("classifier.")

    def get_param_groups(self):
        encoder = [
            parameter
            for name, parameter in self.backbone.named_parameters()
            if not name.startswith("classifier.")
        ]
        head = list(self.backbone.classifier.parameters())
        return [
            {"params": encoder, "lr_scale": float(getattr(self.params, "encoder_lr_scale", 1.0))},
            {"params": head, "lr_scale": float(getattr(self.params, "classifier_lr_scale", 1.0))},
        ]
