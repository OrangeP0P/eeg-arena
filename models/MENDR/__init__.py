"""MENDR model registration."""
from data.finetune import FinetuneDataLoader
from models.registry import register_model

from .config import MENDRConfig
from .models.finetune_model import Model as MENDRFinetune

register_model(
    name="mendr",
    model_class=MENDRFinetune,
    config_class=MENDRConfig,
    dataset_adapter_class=FinetuneDataLoader,
)

__all__ = ["MENDRConfig", "MENDRFinetune"]
