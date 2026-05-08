"""Base class for equity-underlying models.

A ``Model`` knows the spot, risk-free rate, and dividend yield, and
exposes a characteristic function

    char_function(omega, T) = E[ exp(i * omega * log(S_T)) ]

This is the canonical interface used by the Carr-Madan FFT pricer in
``cedardev.equity.pricers.carrmadan``. Time-homogeneous Lévy models
(those in ``cedardev.equity.solvers.fst.models``) are *not* required
to subclass ``Model``; they have their own ``psi(omega)`` interface
tailored to FST time-stepping.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model(ABC):
    spot: float
    r: float
    q: float

    def __post_init__(self) -> None:
        if self.spot <= 0:
            raise ValueError("spot must be positive")

    @abstractmethod
    def char_function(self, omega: np.ndarray, T: float) -> np.ndarray:
        """E[exp(i*omega*log(S_T))] under the risk-neutral measure."""

    def martingale_check(self, T: float = 1.0) -> float:
        """E[S_T] / S_0 should equal exp((r - q) * T).

        Computed as |char_function(-i, T) / S_0 - exp((r-q)*T)|.
        Useful as a sanity test in subclasses.
        """
        phi = self.char_function(np.array([-1j]), T)[0]
        target = self.spot * np.exp((self.r - self.q) * T)
        return float(abs(phi - target))
