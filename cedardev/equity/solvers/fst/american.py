"""American option pricing via FST + operator splitting.

Algorithm (per time step dt = T/M):

    v* = IFFT( FFT(v) * exp(psi(omega) * dt) )    # continuation
    v  = max(v*, payoff)                          # early exercise

This is equivalent to a Bermudan with M exercise dates and converges
linearly in dt to the true American price. Surkov's penalty method
yields O(dt^2) convergence at the cost of a fixed-point inner loop;
listed here as a future enhancement.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from ._engine import fst_step
from ._grid import default_log_range, make_grid
from .models import LevyModel


_OptType = Literal["call", "put"]


class FSTAmerican:
    def __init__(
        self,
        model: LevyModel,
        n_grid: int = 2 ** 13,
        n_time: int = 200,
        log_range: float | None = None,
    ) -> None:
        if n_time <= 0:
            raise ValueError("n_time must be positive")
        self.model = model
        self.n_grid = n_grid
        self.n_time = n_time
        self.log_range = log_range

    def price(self, K: float, T: float, option_type: _OptType = "put") -> float:
        if K <= 0:
            raise ValueError("strike must be positive")
        if T <= 0:
            raise ValueError("expiry must be positive")
        if option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")

        sigma_eff = self.model.stdev_rate()
        L = self.log_range or default_log_range(sigma_eff, T, k=15.0)

        grid = make_grid(self.model.spot, self.n_grid, L)
        S = np.exp(grid.x)

        if option_type == "call":
            intrinsic = np.maximum(S - K, 0.0)
        else:
            intrinsic = np.maximum(K - S, 0.0)

        dt = T / self.n_time
        kernel = np.exp(self.model.psi(grid.omega) * dt)

        # Walk backward from expiry. Discount each step so that comparison
        # with the (undiscounted) intrinsic is correct.
        v = intrinsic.copy()
        disc_step = float(np.exp(-self.model.r * dt))

        for _ in range(self.n_time):
            v = fst_step(v, kernel) * disc_step       # discounted continuation
            v = np.maximum(v, intrinsic)              # early exercise

        return max(float(v[self.n_grid // 2]), 0.0)
