"""
2026-07-02
Delete all functions except those that use the Butterworth filter
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

# ----------------------------------------------------------------------------------------------------------------------
# Note
#
# frequency of the fft
# f_k = k / (N * dt) -> k = f_k * N * dt
#
# ----------------------------------------------------------------------------------------------------------------------


def _apply_butterworth(x: np.ndarray, dt: float, wn, btype: str, order: int):
    """
    Apply Butterworth filter
    ------------
    :param x:        Input data. 1D array or 2D array (data number x duration)
    :param dt:       Time step
    :param wn:       Cutoff frequency [Hz] (band pass: [fc_low, fc_high])
    :param btype     "bandpass" / "lowpass" / "highpass"
    :return:         Filtered data. 1D array or 2D array (data number x duration)
    """

    x = np.asarray(x, dtype=np.float64)

    if x.ndim not in (1, 2):
        raise ValueError("Input data must be 1D or 2D")

    # Initialize filter
    sos = butter(order, wn, btype=btype, output="sos", fs=1.0 / dt)
    out = sosfiltfilt(sos, x, axis=-1)

    return out


def band_pass_filter(
    x: np.ndarray, dt: float, fc_low: float, fc_high: float, order: int = 4
):
    """
    :param x:           Input data. 1D array or 2D array (data number x duration)
    :param dt:          Time step [s]
    :param fc_low:      Cutoff frequency (low) [Hz]
    :param fc_high:     Cutoff frequency (high) [Hz]
    :param order:       Filter order
    """
    if not (0.0 < fc_low < fc_high):
        raise ValueError("fc_low must be smaller than fc_high")

    return _apply_butterworth(x, dt, [fc_low, fc_high], "bandpass", order)


def low_pass_filter(x: np.ndarray, dt: float, fc_high: float, order: int = 4):
    if fc_high <= 0:
        raise ValueError("fc_high must be positive")

    return _apply_butterworth(x, dt, fc_high, "lowpass", order)


def high_pass_filter(x: np.ndarray, dt: float, fc_low: float, order: int = 4):
    if fc_low <= 0:
        raise ValueError("fc_low must be positive")

    return _apply_butterworth(x, dt, fc_low, "highpass", order)
