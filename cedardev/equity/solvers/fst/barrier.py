"""Barrier option pricing via FST.

Supports up-and-out (UO), down-and-out (DO), and the 'in' variants via
in-out parity:

    in_price = vanilla_price - out_price

Continuous monitoring zeroes the value at knocked-out grid nodes after
every FST step. Discrete monitoring only zeroes at the specified
monitoring dates.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from ._engine import fst_step
from ._grid import default_log_range, make_grid
from .european import FSTEuropean
from .models import LevyModel


_OptType = Literal["call", "put"]
_BarrierType = Literal["UO", "DO", "UI", "DI"]
_Monitoring = Literal["continuous", "discrete"]


class FSTBarrier:
    def __init__(
        self,
        model: LevyModel,
        n_grid: int = 2 ** 13,
        n_time: int = 400,
        log_range: float | None = None,
    ) -> None:
        if n_time <= 0:
            raise ValueError("n_time must be positive")
        self.model = model
        self.n_grid = n_grid
        self.n_time = n_time
        self.log_range = log_range

    def price(
        self,
        K: float,
        T: float,
        option_type: _OptType,
        barrier: float,
        barrier_type: _BarrierType,
        monitoring: _Monitoring = "continuous",
        n_monitor: int | None = None,
        rebate: float = 0.0,
    ) -> float:
        if K <= 0:
            raise ValueError("strike must be positive")
        if T <= 0:
            raise ValueError("expiry must be positive")
        if barrier <= 0:
            raise ValueError("barrier must be positive")
        if option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")
        if barrier_type not in ("UO", "DO", "UI", "DI"):
            raise ValueError("barrier_type must be one of UO/DO/UI/DI")

        # In-out parity: price the 'out' version, then convert if needed.
        if barrier_type in ("UI", "DI"):
            out_type = "UO" if barrier_type == "UI" else "DO"
            vanilla = FSTEuropean(self.model, self.n_grid, self.log_range)
            v_full = vanilla.price(K, T, option_type)
            v_out = self.price(K, T, option_type, barrier, out_type,
                               monitoring, n_monitor, rebate=0.0)
            return max(v_full - v_out, 0.0)

        # Knock-out path
        sigma_eff = self.model.stdev_rate()
        L = self.log_range or default_log_range(sigma_eff, T, k=15.0)
        grid = make_grid(self.model.spot, self.n_grid, L)
        S = np.exp(grid.x)

        # initial check: spot already past barrier?
        if barrier_type == "UO" and self.model.spot >= barrier:
            return float(rebate * np.exp(-self.model.r * T))
        if barrier_type == "DO" and self.model.spot <= barrier:
            return float(rebate * np.exp(-self.model.r * T))

        # knockout mask: True where the value should be zeroed
        if barrier_type == "UO":
            ko_mask = S >= barrier
        else:  # DO
            ko_mask = S <= barrier

        # terminal payoff (already respecting barrier)
        if option_type == "call":
            payoff = np.maximum(S - K, 0.0)
        else:
            payoff = np.maximum(K - S, 0.0)
        payoff = np.where(ko_mask, rebate, payoff)

        dt = T / self.n_time
        kernel = np.exp(self.model.psi(grid.omega) * dt)
        disc_step = float(np.exp(-self.model.r * dt))

        # build set of monitoring step indices (1..n_time)
        if monitoring == "continuous":
            monitor_steps = set(range(1, self.n_time + 1))
        else:
            if n_monitor is None or n_monitor < 1:
                raise ValueError("n_monitor required for discrete monitoring")
            monitor_steps = {
                int(round(k * self.n_time / n_monitor))
                for k in range(1, n_monitor + 1)
            }

        v = payoff.copy()
        for step in range(1, self.n_time + 1):
            v = fst_step(v, kernel) * disc_step
            if step in monitor_steps:
                v = np.where(ko_mask,
                             rebate * np.exp(-self.model.r * step * dt),
                             v)

        return max(float(v[self.n_grid // 2]), 0.0)
