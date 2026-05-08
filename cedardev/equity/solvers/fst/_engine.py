"""FST time-step kernel.

A single FST step advances the option value v by dt under a Lévy process
with characteristic exponent psi(omega):

    v_new = IFFT( FFT(v) * exp(psi(omega) * dt) )

The result is real up to floating-point error; we discard the imaginary
part. The kernel is unconditionally stable: psi(omega) has Re psi <= 0
for all admissible Lévy models, so the symbol exp(psi*dt) is bounded
by 1 in magnitude.
"""
from __future__ import annotations

import numpy as np


def fst_step(v: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Single FST step. ``kernel = exp(psi(omega) * dt)`` precomputed."""
    return np.fft.ifft(np.fft.fft(v) * kernel).real


def fst_evolve(v: np.ndarray, kernel: np.ndarray, n_steps: int) -> np.ndarray:
    """Apply ``n_steps`` FST steps in one shot using kernel^n in Fourier domain.

    For European pricing we only need a single big step; this helper
    wraps that for clarity.
    """
    if n_steps == 1:
        return fst_step(v, kernel)
    return np.fft.ifft(np.fft.fft(v) * (kernel ** n_steps)).real
