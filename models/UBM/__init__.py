"""Universal Brain Model registration."""

from data.finetune import FinetuneDataLoader
from models.registry import register_model

from .config import UBMConfig
from .models.finetune_model import Model as UBMFinetune

register_model(
    name="ubm",
    model_class=UBMFinetune,
    config_class=UBMConfig,
    dataset_adapter_class=FinetuneDataLoader,
)

__all__ = ["UBMConfig", "UBMFinetune"]
