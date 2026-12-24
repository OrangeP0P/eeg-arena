"""BrainPro model registration."""
from data.finetune import FinetuneDataLoader
from models.registry import register_model

from .config import BrainProConfig
from .models.finetune_model import Model as BrainProFinetune

register_model(
    name="brainpro",
    model_class=BrainProFinetune,
    config_class=BrainProConfig,
    dataset_adapter_class=FinetuneDataLoader,
)

__all__ = ["BrainProConfig", "BrainProFinetune"]
