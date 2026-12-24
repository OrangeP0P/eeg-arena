"""Configuration for MENDR."""
import argparse


class MENDRConfig:
    MODEL_KEYS = [
        "d_spatial", "n_filters", "sampling_rate", "window_samples", "stride_samples",
        "d_model", "n_heads", "n_transformer_layers", "d_temporal", "temporal_kernel",
        "n_temporal_layers", "dropout", "ca_d_key", "ca_n_heads", "temporal_version",
        "n_temporal_windows", "load_spatial_projection",
    ]
    WEIGHT_VARIANTS = {
        "base": {"file": "pretrained.pth", "description": "Official MENDR encoder"},
    }
    DEFAULT_VARIANT = "base"
    WEIGHTS_DIR = "./models/Weights/MENDR"

    @staticmethod
    def get_model_keys():
        return MENDRConfig.MODEL_KEYS.copy()

    @staticmethod
    def get_input_constraints():
        return {"required_input_format": "raw", "supports_pretrained": True}

    @staticmethod
    def add_args(parser, mode="all"):
        if mode not in {"all", "finetune"}:
            return
        parser.set_defaults(pipeline="datasets/pipelines/mendr.py")
        group = parser.add_argument_group("MENDR options")
        values = (
            ("d_spatial", int, 32), ("n_filters", int, 4), ("sampling_rate", int, 200),
            ("window_samples", int, 64), ("stride_samples", int, 32), ("d_model", int, 128),
            ("n_heads", int, 4), ("n_transformer_layers", int, 4), ("d_temporal", int, 64),
            ("temporal_kernel", int, 15), ("n_temporal_layers", int, 2), ("dropout", float, 0.1),
            ("ca_d_key", int, 64), ("ca_n_heads", int, 4), ("temporal_version", int, 1),
            ("n_temporal_windows", int, 8),
        )
        for name, value_type, default in values:
            group.add_argument(f"--{name}", type=value_type, default=default)
        group.add_argument(
            "--load_spatial_projection",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Load the released channel-agnostic spatial projection.",
        )
        group.add_argument(
            "--foundation_dir",
            default="./models/Weights/MENDR/pretrained.pth",
            help="MENDR pretrained checkpoint.",
        )
        group.add_argument("--variant", choices=tuple(MENDRConfig.WEIGHT_VARIANTS), default=None)
