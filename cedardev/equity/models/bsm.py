"""Black-Scholes-Merton model.

The standard log-normal diffusion. Provides:

- closed-form European call/put pricing
- characteristic function (for use with the Carr-Madan FFT pricer
  or for cross-checks against any other char-function-based engine)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from cedardev.equity.utils.bs_formulas import call_price, put_price

from .base import Model


@dataclass(frozen=True)
class BlackScholes(Model):
    sigma: float = 0.2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")

    # --- analytic pricing ---

    def price(self, K: float, T: float,
              option_type: Literal["call", "put"] = "call") -> float:
        if K <= 0:
            raise ValueError("strike must be positive")
        if T <= 0:
            raise ValueError("expiry must be positive")
        if option_type == "call":
            return float(call_price(self.spot, K, self.r, self.q,
                                    self.sigma, T))
        elif option_type == "put":
            return float(put_price(self.spot, K, self.r, self.q,
                                   self.sigma, T))
        raise ValueError("option_type must be 'call' or 'put'")

    # --- characteristic function ---

    def char_function(self, omega: np.ndarray, T: float) -> np.ndarray:
        """E[exp(i*omega*log(S_T))] under risk-neutral measure.

        log(S_T) ~ Normal(log(S_0) + (r - q - 0.5*sigma^2)*T, sigma^2 * T)
        """
        omega = np.asarray(omega, dtype=np.complex128)
        mu = np.log(self.spot) + (self.r - self.q - 0.5 * self.sigma ** 2) * T
        var = self.sigma ** 2 * T
        return np.exp(1j * omega * mu - 0.5 * omega ** 2 * var)
