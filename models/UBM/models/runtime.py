"""Import the official UBM encoder inside EEG-Arena's namespace layout."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType


def load_ubm_encoder(checkpoint_dir: Path):
    # TorchTitan eagerly imports its *text-training* dataloader when importing
    # the Llama attention blocks used by UBM.  That dataloader imports the PyPI
    # ``datasets`` package, while EEG-Arena itself owns ``datasets``.  UBM uses
    # neither text dataloader; suppress only that unrelated eager import so
    # both packages can retain their own normal names and implementations.
    key = "torchtitan.hf_datasets.text_datasets"
    inserted = key not in sys.modules
    if inserted:
        text_data = ModuleType(key)

        def unavailable(*_args, **_kwargs):
            raise RuntimeError("TorchTitan's text dataloader is not part of UBM EEG inference")

        text_data.build_text_dataloader = unavailable
        text_data.build_text_validation_dataloader = unavailable
        sys.modules[key] = text_data

    try:
        from universal_brain import load_encoder

        return load_encoder(checkpoint_dir, device="eeg", progress=False)
    finally:
        if inserted and sys.modules.get(key) is text_data:
            del sys.modules[key]
