"""Configuration for BrainPro-base."""


class BrainProConfig:
    MODEL_KEYS = ["brainpro_branch", "brainpro_micro_batch", "hidden_factor", "dropout"]
    WEIGHT_VARIANTS = {
        "base": {"file": "brainpro-base.pth", "description": "Official BrainPro V1 base encoder"},
    }
    DEFAULT_VARIANT = "base"
    WEIGHTS_DIR = "./models/Weights/BrainPro"

    @staticmethod
    def get_model_keys():
        return BrainProConfig.MODEL_KEYS.copy()

    @staticmethod
    def get_input_constraints():
        return {"required_input_format": "raw", "supports_pretrained": True}

    @staticmethod
    def add_args(parser, mode="all"):
        if mode not in {"all", "finetune"}:
            return
        parser.set_defaults(pipeline="datasets/pipelines/brainpro.py")
        group = parser.add_argument_group("BrainPro options")
        group.add_argument(
            "--brainpro_branch",
            type=int,
            choices=(0, 1, 2),
            default=2,
            help="Process encoder: 0=affective/cognitive, 1=motor, 2=other.",
        )
        group.add_argument("--hidden_factor", type=int, default=1)
        group.add_argument(
            "--brainpro_micro_batch",
            type=int,
            default=64,
            help="Encoder micro-batch used to keep long epochs within 24 GB GPUs.",
        )
        group.add_argument("--dropout", type=float, default=0.1)
        group.add_argument(
            "--foundation_dir",
            default="./models/Weights/BrainPro/brainpro-base.pth",
            help="BrainPro pretrained checkpoint.",
        )
        group.add_argument("--variant", choices=tuple(BrainProConfig.WEIGHT_VARIANTS), default=None)
