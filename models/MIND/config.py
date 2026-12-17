"""EEG-Arena configuration for the MIND encoder."""

from dataclasses import dataclass

WEIGHTS_DIRECTORY = "models/Weights/MIND"
DEFAULT_CHECKPOINT = f"{WEIGHTS_DIRECTORY}/mind-base.safetensors"


@dataclass
class MINDDefaults:
    """Defaults retained as documentation and for IDE completion."""

    dropout: float = 0.1
    mindx_pooling: str = "last"
    mindx_region_temperature: float = 0.35
    foundation_dir: str = DEFAULT_CHECKPOINT


class MINDConfig:
    """Model-specific arguments and fixed v02 architecture metadata."""

    MODEL_KEYS = [
        "dropout",
        "mindx_pooling",
        "mindx_region_temperature",
        "mindx_coordinate_registry",
    ]
    WEIGHT_VARIANTS = {
        "base": {
            "file": "mind-base.safetensors",
            "description": "MIND base encoder (22 layers, endpoint-aware geometry)",
        }
    }
    DEFAULT_VARIANT = "base"
    WEIGHTS_DIR = WEIGHTS_DIRECTORY

    @staticmethod
    def get_model_keys():
        return MINDConfig.MODEL_KEYS.copy()

    @staticmethod
    def get_input_constraints():
        return {
            "required_input_format": "raw",
            "required_patch_size": 200,
            "supports_pretrained": True,
        }

    @staticmethod
    def add_args(parser, mode="all"):
        if mode not in {"all", "finetune"}:
            return

        parser.set_defaults(pipeline="datasets/pipelines/reve.py")
        group = parser.add_argument_group("MIND fine-tune options")
        group.add_argument(
            "--dropout",
            type=float,
            default=MINDDefaults.dropout,
            help="Classifier dropout (default: 0.1).",
        )
        group.add_argument(
            "--mind_pooling", "--mindx_pooling",
            dest="mindx_pooling",
            choices=("last", "last_avg"),
            default=MINDDefaults.mindx_pooling,
            help="Query-attention or mean token pooling (default: last).",
        )
        group.add_argument(
            "--mind_region_temperature", "--mindx_region_temperature",
            dest="mindx_region_temperature",
            type=float,
            default=MINDDefaults.mindx_region_temperature,
            help="Angular soft-region projection temperature (default: 0.35).",
        )
        group.add_argument(
            "--mind_coordinate_registry", "--mindx_coordinate_registry",
            dest="mindx_coordinate_registry",
            type=str,
            default=None,
            help="Optional override for the packaged MIND common-head coordinate registry.",
        )
        group.add_argument(
            "--foundation_dir",
            type=str,
            default=MINDDefaults.foundation_dir,
            help="MIND safetensors checkpoint path.",
        )
        group.add_argument(
            "--variant",
            choices=tuple(MINDConfig.WEIGHT_VARIANTS),
            default=None,
            help="Named MIND checkpoint variant.",
        )
