import numpy as np


def parzen(
    f_spec: np.ndarray, band_width: float, delta_f: float, f_max: float = 2.0
) -> np.ndarray:
    """
    Smoothing the Fourier amplitude spectrum.

    This function is implemented with reference to Chapter 6 of Osaki (1994),
    "Shin jishindo no supekutoru kaiseki nyumon" [New introduction to spectral analysis
    of earthquake ground motion] (in Japanese).
    Smoothing is performed using a Parzen window

    f_spec : np.ndarray
        One-dimensional array of the Fourier spectrum to be smoothed.
    band_width : float
        Band-width of the Parzen window (unit: Hz)
    delta_f : float
        Frequency increment. Defined as `df = 1 / (N * dt)`
    f_max : float
        Frequency range used to construct the window.
    """

    # Constant
    u = 280 / (band_width * 151)

    # Base kernel
    kernel_range = np.arange(-f_max, f_max + delta_f, delta_f)

    # Window function
    kernel = (
        0.75
        * u
        * (np.sin(0.5 * np.pi * u * kernel_range) / (0.5 * np.pi * u * kernel_range))
        ** 4
    )

    # Apply a correction when f = 0 occurs, as the above equation cannot be evaluated in that case.
    kernel[kernel_range == 0] = 0.75 * u

    smooth_spec = np.convolve(f_spec, kernel, mode="same") * delta_f

    return smooth_spec
