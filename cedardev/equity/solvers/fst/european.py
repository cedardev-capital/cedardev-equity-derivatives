"""European option pricing via FST.

For a time-homogeneous Lévy process the FST step is exact in time, so a
single FFT-multiply-IFFT prices the option at all grid points
simultaneously. Cost: O(N log N).
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from ._engine import fst_evolve
from ._grid import default_log_range, make_grid
from .models import LevyModel


_OptType = Literal["call", "put"]


class FSTEuropean:
    def __init__(
        self,
        model: LevyModel,
        n_grid: int = 2 ** 13,
        log_range: float | None = None,
    ) -> None:
        self.model = model
        self.n_grid = n_grid
        self.log_range = log_range  # resolved per-pricing using T

    def price(self, K: float, T: float, option_type: _OptType = "call") -> float:
        if K <= 0:
            raise ValueError("strike must be positive")
        if T <= 0:
            raise ValueError("expiry must be positive")
        if option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")

        # effective stdev (diffusion + jumps) — used for grid sizing
        sigma_eff = self.model.stdev_rate()
        L = self.log_range or default_log_range(sigma_eff, T, k=15.0)

        grid = make_grid(self.model.spot, self.n_grid, L)
        S = np.exp(grid.x)

        if option_type == "call":
            payoff = np.maximum(S - K, 0.0)
        else:
            payoff = np.maximum(K - S, 0.0)

        psi_vals = self.model.psi(grid.omega)
        kernel = np.exp(psi_vals * T)              # one big step
        v = fst_evolve(payoff, kernel, n_steps=1)

        price = float(v[self.n_grid // 2]) * np.exp(-self.model.r * T)
        return max(price, 0.0)
