"""Flat discount and dividend curves.

Minimal API for now; future versions will add term-structure curves
bootstrapped from market instruments. The flat curves below match the
``model.r`` / ``model.q`` scalar interface used elsewhere.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class _Curve(ABC):
    @abstractmethod
    def rate(self, T: float) -> float:
        """Continuously-compounded zero rate for tenor T (years)."""

    def discount_factor(self, T: float) -> float:
        return float(np.exp(-self.rate(T) * T))


@dataclass(frozen=True)
class DiscountCurve(_Curve):
    r: float = 0.03

    def rate(self, T: float) -> float:
        return float(self.r)


@dataclass(frozen=True)
class DividendCurve(_Curve):
    q: float = 0.0

    def rate(self, T: float) -> float:
        return float(self.q)


def forward(spot: float, T: float,
            disc: DiscountCurve, div: DividendCurve) -> float:
    """Forward price F = S0 * exp((r - q) * T)."""
    return float(spot * np.exp((disc.rate(T) - div.rate(T)) * T))
