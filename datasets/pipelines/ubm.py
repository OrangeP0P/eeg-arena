"""Universal Brain Model EEG preprocessing (released v0.1 tokenizer).

The NeuralSet EEG tokenizer uses a 0.1--75 Hz FIR bandpass, 50/60 Hz
line-noise harmonics, 200 Hz sampling, per-recording/per-channel robust scaling,
and a [-20, 20] clamp.  Label and trigger channels are left untouched.
"""

import numpy as np
from sklearn.preprocessing import RobustScaler

from datasets.pipelines._fm_common import (
    cast_raw_float32,
    data_channel_indices,
    safe_filter,
    safe_resample,
)


def _eeg_picks(raw):
    selected = data_channel_indices(raw)
    eeg = [i for i in selected if raw.get_channel_types(picks=[i])[0] == "eeg"]
    return eeg or selected


def make_pipeline(
    resample: float = 200.0,
    lower_bound: float = 0.1,
    upper_bound: float = 75.0,
    notch: tuple[float, ...] = (50.0, 60.0),
    clamp: float = 20.0,
):
    def pipeline(raw):
        # A recording below 150 Hz cannot be low-passed at 75 Hz before
        # resampling.  Upsample first for those datasets (e.g. 128 Hz KUL/DTU)
        # so the released tokenizer's target band is well-defined.  No new
        # frequencies are introduced above the recording's original Nyquist.
        if float(raw.info["sfreq"]) <= 2.0 * float(upper_bound):
            safe_resample(raw, resample)
        picks = _eeg_picks(raw)
        raw.load_data()
        if picks:
            data = raw._data[picks]
            if not np.isfinite(data).all():
                raise ValueError("UBM preprocessing requires finite EEG samples")
            nyquist = raw.info["sfreq"] / 2.0
            freqs = sorted({
                float(harmonic)
                for fundamental in notch
                for harmonic in np.arange(fundamental, min(nyquist, 301), fundamental)
                if harmonic * 1.0025 + 0.5 < nyquist
            })
            if freqs:
                raw.notch_filter(freqs, picks=picks, phase="zero", verbose=False)
            safe_filter(raw, picks, lower_bound, upper_bound, method="fir")
        safe_resample(raw, resample)
        picks = _eeg_picks(raw)
        if picks:
            raw._data[picks] = RobustScaler().fit_transform(raw._data[picks].T).T
            np.clip(raw._data[picks], -clamp, clamp, out=raw._data[picks])
        return cast_raw_float32(raw)

    return pipeline
