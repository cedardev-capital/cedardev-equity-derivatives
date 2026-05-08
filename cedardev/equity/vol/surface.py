"""Volatility surface data structures.

A ``VolSurface`` is a flat collection of (strike, expiry, implied_vol)
points anchored to a spot, rate, and dividend yield. Slice access by
expiry is supported; smile interpolation for off-grid strikes is left
to the SVI module (or future calibrators).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class VolPoint:
    K: float            # strike
    T: float            # year-fraction to expiry
    iv: float           # implied vol


@dataclass
class VolSurface:
    spot: float
    r: float
    q: float
    points: list[VolPoint] = field(default_factory=list)

    def expiries(self) -> list[float]:
        """Sorted unique list of expiries present."""
        return sorted({p.T for p in self.points})

    def slice(self, T: float, atol: float = 1e-9) -> list[VolPoint]:
        """All points with expiry within ``atol`` of ``T``, sorted by K."""
        return sorted([p for p in self.points if abs(p.T - T) < atol],
                      key=lambda p: p.K)

    def as_arrays(self, T: float | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (K, T, iv) arrays. If T is given, return only that slice."""
        if T is None:
            pts = self.points
        else:
            pts = self.slice(T)
        if not pts:
            return (np.array([]), np.array([]), np.array([]))
        return (
            np.array([p.K for p in pts]),
            np.array([p.T for p in pts]),
            np.array([p.iv for p in pts]),
        )

    @classmethod
    def from_arrays(
        cls,
        spot: float, r: float, q: float,
        strikes: Iterable[float],
        expiries: Iterable[float],
        ivs: Iterable[float],
    ) -> "VolSurface":
        pts = [VolPoint(K=float(k), T=float(t), iv=float(v))
               for k, t, v in zip(strikes, expiries, ivs)]
        return cls(spot=spot, r=r, q=q, points=pts)
