"""SVI ('Stochastic Volatility Inspired') volatility smile parameterization.

Raw SVI (Gatheral 2004): for log-moneyness k = log(K/F),

    omega(k) = a + b * { rho * (k - m) + sqrt( (k - m)^2 + sigma^2 ) }

where omega(k) = total variance = sigma_BS(k)^2 * T.

Parameter constraints
---------------------
- b      >= 0
- |rho|  <= 1
- sigma  >  0
- a + b * sigma * sqrt(1 - rho^2) >= 0  (positivity of total variance)

The SVI form has 5 parameters per slice. It captures the wing-linearity
and at-the-money curvature observed in equity index smiles. Calibration
to an option slice is provided in
``cedardev.equity.calibration.svi.fit_svi_slice``.

Reference
---------
Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility
    parameterization with application to the valuation of volatility
    derivatives. Global Derivatives & Risk Management.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def validate(self) -> None:
        if self.b < 0:
            raise ValueError("SVI: b must be non-negative")
        if not (-1.0 <= self.rho <= 1.0):
            raise ValueError("SVI: rho must be in [-1, 1]")
        if self.sigma <= 0:
            raise ValueError("SVI: sigma must be positive")
        floor = self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho ** 2)
        if floor < -1e-12:
            raise ValueError(
                "SVI: total-variance floor a + b*sigma*sqrt(1-rho^2) is negative"
            )


def svi_total_variance(params: SVIParams, k: np.ndarray) -> np.ndarray:
    """Raw SVI total variance omega(k) = sigma_BS^2 * T."""
    k = np.asarray(k, dtype=float)
    return (params.a
            + params.b * (params.rho * (k - params.m)
                          + np.sqrt((k - params.m) ** 2
                                    + params.sigma ** 2)))


def svi_implied_vol(params: SVIParams, k: np.ndarray, T: float) -> np.ndarray:
    """Convert SVI total variance to implied vol."""
    if T <= 0:
        raise ValueError("T must be positive")
    omega = svi_total_variance(params, k)
    omega = np.maximum(omega, 1e-12)
    return np.sqrt(omega / T)
