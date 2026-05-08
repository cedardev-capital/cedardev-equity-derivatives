"""Heston (1993) stochastic volatility model.

Risk-neutral dynamics:

    d log S = (r - q - 0.5 v) dt + sqrt(v) dW^S
    d v     = kappa (theta - v) dt + sigma_v sqrt(v) dW^v
    d<W^S, W^v> = rho dt

Parameters
----------
v0      : initial variance (sigma_0^2)
kappa   : mean-reversion speed of variance
theta   : long-run variance
sigma_v : vol-of-vol
rho     : correlation between spot and variance Brownians

Implementation notes
--------------------
The characteristic function is given by

    phi(omega, T) = exp( i*omega*(log(S_0) + (r - q)*T)
                        + C(omega, T) + D(omega, T) * v_0 )

Two equivalent closed forms exist; the original Heston formula has a
branch-cut crossing for long maturities. We use the "Little Heston Trap"
form of Albrecher et al. (2007), which is numerically stable for all
maturities and parameters used in practice.

Reference
---------
Heston, S. (1993). A Closed-Form Solution for Options with Stochastic
    Volatility...  Review of Financial Studies, 6(2), 327-343.
Albrecher, H., Mayer, P., Schoutens, W., & Tistaert, J. (2007). The
    Little Heston Trap. Wilmott Magazine, January 2007.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import Model


@dataclass(frozen=True)
class Heston(Model):
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    sigma_v: float = 0.3
    rho: float = -0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.v0 <= 0:
            raise ValueError("v0 must be positive")
        if self.kappa <= 0:
            raise ValueError("kappa must be positive")
        if self.theta <= 0:
            raise ValueError("theta must be positive")
        if self.sigma_v <= 0:
            raise ValueError("sigma_v must be positive")
        if not (-1.0 <= self.rho <= 1.0):
            raise ValueError("rho must be in [-1, 1]")

    def feller_satisfied(self) -> bool:
        """Feller condition: 2 kappa theta >= sigma_v^2 keeps v > 0 a.s."""
        return 2.0 * self.kappa * self.theta >= self.sigma_v ** 2

    def char_function(self, omega: np.ndarray, T: float) -> np.ndarray:
        """E[exp(i*omega*log(S_T))] in Albrecher et al. (2007) form."""
        omega = np.asarray(omega, dtype=np.complex128)
        kappa, theta, sigma_v, rho, v0 = (self.kappa, self.theta,
                                          self.sigma_v, self.rho, self.v0)

        # Drift component from log-spot
        drift = 1j * omega * (np.log(self.spot) + (self.r - self.q) * T)

        # Albrecher "little trap" form
        b = kappa - 1j * rho * sigma_v * omega
        d = np.sqrt(b ** 2 + sigma_v ** 2 * (1j * omega + omega ** 2))

        g = (b - d) / (b + d)
        # Be careful with division: when |1 - g exp(-d T)| is tiny we
        # rely on numpy's complex arithmetic; for well-conditioned
        # parameters (the typical case) this is fine.
        exp_dT = np.exp(-d * T)
        denom = 1.0 - g * exp_dT
        # safeguard
        denom = np.where(np.abs(denom) < 1e-300,
                         np.complex128(1e-300), denom)

        D = ((b - d) / sigma_v ** 2) * (1.0 - exp_dT) / denom

        log_term = np.log((1.0 - g * exp_dT) / (1.0 - g))
        C = (kappa * theta / sigma_v ** 2) \
            * ((b - d) * T - 2.0 * log_term)

        return np.exp(drift + C + D * v0)
