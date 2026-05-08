"""Carr-Madan (1999) FFT pricer for European calls.

Prices a European call option as

    C(K, T) = exp(-alpha * log(K)) / pi * Re integral_0^inf
              exp(-i*omega*log(K)) * psi_CM(omega) d omega

with

    psi_CM(omega) = exp(-r*T) * phi(omega - i(alpha+1), T)
                    / ( alpha^2 + alpha - omega^2 + i(2*alpha + 1)*omega )

where phi is the characteristic function of log(S_T) under the risk-
neutral measure. The damping factor ``alpha > 0`` makes the modified
call price L^1-integrable so that the FFT representation is exact.

This pricer works for *any* model that exposes a ``char_function``,
including BlackScholes (where it reproduces the closed form) and
Heston. Cost: a single FFT, O(N log N).

Reference
---------
Carr, P., & Madan, D. (1999). Option Valuation Using the Fast Fourier
    Transform. Journal of Computational Finance, 2(4), 61-73.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from cedardev.equity.models.base import Model


class CarrMadanPricer:
    """Carr-Madan FFT pricer.

    Parameters
    ----------
    model     : any Model exposing ``char_function(omega, T)``
    n         : FFT size, power of 2 (default 4096)
    eta       : grid spacing in frequency space (default 0.25)
    alpha     : Carr-Madan damping factor (default 1.5)
    """

    def __init__(self, model: Model, n: int = 2 ** 12,
                 eta: float = 0.25, alpha: float = 1.5) -> None:
        if n <= 0 or (n & (n - 1)) != 0:
            raise ValueError("n must be a power of 2")
        if eta <= 0:
            raise ValueError("eta must be positive")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.model = model
        self.n = n
        self.eta = eta
        self.alpha = alpha

    def price(self, K: float, T: float,
              option_type: Literal["call", "put"] = "call") -> float:
        if K <= 0:
            raise ValueError("strike must be positive")
        if T <= 0:
            raise ValueError("expiry must be positive")
        if option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")

        n, eta, alpha = self.n, self.eta, self.alpha
        lam = 2.0 * np.pi / (n * eta)         # log-strike spacing
        b = n * lam / 2.0                     # log-strike half-range
        log_strikes = -b + lam * np.arange(n)

        # frequency grid
        v = eta * np.arange(n)
        # Composite Simpson 1/3 weights for the FFT integral.
        # Pattern: (eta/3) * [1, 4, 2, 4, 2, ..., 4, 2]   (zero-indexed)
        simpson = np.empty(n)
        simpson[0::2] = 2.0
        simpson[1::2] = 4.0
        simpson[0] = 1.0
        simpson *= eta / 3.0

        # phi(v - i*(alpha+1), T)
        u = v - 1j * (alpha + 1.0)
        phi = self.model.char_function(u, T)

        # psi_CM
        denom = alpha ** 2 + alpha - v ** 2 + 1j * (2.0 * alpha + 1.0) * v
        psi = np.exp(-self.model.r * T) * phi / denom

        # integrand
        x = np.exp(1j * b * v) * psi * simpson

        # FFT
        y = np.fft.fft(x).real
        call_grid = np.exp(-alpha * log_strikes) / np.pi * y

        # interpolate at the requested log strike
        log_K = np.log(K)
        # locate the bracket
        idx = int(np.searchsorted(log_strikes, log_K))
        if idx <= 0:
            return self._fallback_intrinsic(K, T, option_type)
        if idx >= n:
            return self._fallback_intrinsic(K, T, option_type)

        # linear interpolation in log-strike
        x0, x1 = log_strikes[idx - 1], log_strikes[idx]
        y0, y1 = call_grid[idx - 1], call_grid[idx]
        call = y0 + (y1 - y0) * (log_K - x0) / (x1 - x0)
        call = max(float(call), 0.0)

        if option_type == "call":
            return call
        # put-call parity
        return max(call - self.model.spot * np.exp(-self.model.q * T)
                   + K * np.exp(-self.model.r * T), 0.0)

    def _fallback_intrinsic(self, K: float, T: float, option_type: str) -> float:
        S = self.model.spot
        if option_type == "call":
            return float(max(S * np.exp(-self.model.q * T)
                             - K * np.exp(-self.model.r * T), 0.0))
        return float(max(K * np.exp(-self.model.r * T)
                         - S * np.exp(-self.model.q * T), 0.0))
