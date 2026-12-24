"""MENDR preprocessing from the official release loaders.

The encoder was trained at 200 Hz on Q30 line-noise notch filtering, a
zero-phase fifth-order 0.1--75 Hz Butterworth band-pass, and values expressed
as microvolts divided by 100. EEG-Arena inputs stored in volts or microvolts
are detected record by record.
"""
from datasets.pipelines._fm_common import (
    cast_raw_float32,
    data_channel_indices,
    safe_resample,
    scale_to_uv_per_100,
    set_average_reference,
    zero_phase_butterworth,
    zero_phase_iir_notch,
)


def make_pipeline(
    resample: float = 200.0,
    lower_bound: float = 0.1,
    upper_bound: float = 75.0,
    notch: float = 50.0,
    quality_factor: float = 30.0,
    filter_order: int = 5,
    average_reference: bool = False,
    scale="auto",
):
    def pipeline(raw):
        picks = data_channel_indices(raw)
        zero_phase_iir_notch(raw, picks, notch, quality_factor)
        if average_reference:
            set_average_reference(raw)
        picks = data_channel_indices(raw)
        zero_phase_butterworth(raw, picks, lower_bound, upper_bound, filter_order)
        safe_resample(raw, resample)
        picks = data_channel_indices(raw)
        scale_to_uv_per_100(raw, picks, scale)
        cast_raw_float32(raw)
        return raw

    return pipeline
