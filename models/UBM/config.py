"""Configuration for the four released UBM EEG encoders."""


class UBMConfig:
    MODEL_KEYS = ["variant", "foundation_dir", "ubm_max_batch_patches", "ubm_max_batch_size", "dropout"]
    WEIGHT_VARIANTS = {
        size: {"file": size, "description": f"Official UBM v0.1 {size} encoder"}
        for size in ("xtiny", "tiny", "small", "base")
    }
    DEFAULT_VARIANT = "base"
    WEIGHTS_DIR = "./models/Weights/UBM"

    @staticmethod
    def get_model_keys():
        return UBMConfig.MODEL_KEYS.copy()

    @staticmethod
    def get_input_constraints():
        return {"required_input_format": "raw", "supports_pretrained": True}

    @staticmethod
    def add_args(parser, mode="all"):
        if mode not in {"all", "finetune"}:
            return
        parser.set_defaults(pipeline="datasets/pipelines/ubm.py")
        group = parser.add_argument_group("UBM options")
        group.add_argument("--variant", choices=tuple(UBMConfig.WEIGHT_VARIANTS), default="base")
        group.add_argument("--foundation_dir", default=UBMConfig.WEIGHTS_DIR)
        group.add_argument("--ubm_max_batch_patches", type=int, default=2048)
        group.add_argument("--ubm_max_batch_size", type=int, default=None)
        group.add_argument("--dropout", type=float, default=0.1)
