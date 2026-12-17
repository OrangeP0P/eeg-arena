"""MIND model package."""

from data.finetune import FinetuneDataLoader
from models.registry import register_model

from .config import MINDConfig
from .models.coordinates import partition_resolvable_channels
from .models.finetune_model import Model as MINDFinetune


def _resolve_model_channels(channel_names, *, channel_system, params):
    supported, _ = partition_resolvable_channels(
        channel_names,
        channel_system,
        registry_path=getattr(params, "mindx_coordinate_registry", None),
    )
    return supported


register_model(
    name="mind",
    model_class=MINDFinetune,
    config_class=MINDConfig,
    dataset_adapter_class=FinetuneDataLoader,
    model_channel_resolver=_resolve_model_channels,
)

__all__ = ["MINDConfig", "MINDFinetune", "FinetuneDataLoader"]
