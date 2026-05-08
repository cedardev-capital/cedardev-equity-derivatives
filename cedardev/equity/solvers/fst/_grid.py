"""FFT grid utilities for FST pricing.

The log-price grid is centered on log(S_0) so that the option price
at the spot is read off at the central grid index. The frequency grid
is the standard numpy FFT layout (positive frequencies first, then
negative — handled by np.fft.fftfreq).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FSTGrid:
    x: np.ndarray         # log-price nodes, shape (n,)
    omega: np.ndarray     # angular frequency nodes, shape (n,)
    dx: float             # log-price spacing
    n: int                # grid size, must be power of 2
    s0: float             # spot, lies at index n // 2


def make_grid(s0: float, n: int, log_range: float) -> FSTGrid:
    """Build a power-of-two log-price grid centered on log(s0).

    Parameters
    ----------
    s0          : spot price
    n           : grid size, must be a power of 2
    log_range   : half-width L; grid spans log(s0) +/- L
    """
    if s0 <= 0:
        raise ValueError("spot must be positive")
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError("n must be a power of 2")
    if log_range <= 0:
        raise ValueError("log_range must be positive")

    dx = 2.0 * log_range / n
    x = np.log(s0) + (np.arange(n) - n // 2) * dx
    omega = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    return FSTGrid(x=x, omega=omega, dx=dx, n=n, s0=s0)


def default_log_range(sigma: float, T: float, k: float = 15.0) -> float:
    """Heuristic half-width: k standard deviations of log-price.

    Default k=15 is conservative enough to handle heavy-tailed Lévy
    processes (Kou, NIG, CGMY) at n_grid=2^13. For pure Gaussian-tail
    models (BSM, Merton with small jumps), k=10 would suffice but the
    extra range costs nothing meaningful.
    """
    return float(k * max(sigma, 0.01) * np.sqrt(max(T, 1e-3)))
