"""Implied volatility root finder (Brent's method).

Solves BS_call(sigma) = market_price for sigma in [sigma_lo, sigma_hi].
"""
from __future__ import annotations

from typing import Literal

from scipy.optimize import brentq

from cedardev.equity.utils.bs_formulas import call_price, put_price


def implied_vol(
    market_price: float,
    spot: float,
    K: float,
    r: float,
    q: float,
    T: float,
    option_type: Literal["call", "put"] = "call",
    sigma_lo: float = 1e-4,
    sigma_hi: float = 5.0,
    tol: float = 1e-8,
) -> float:
    """Return the BSM implied vol for the given market price.

    Raises
    ------
    ValueError if no solution exists in [sigma_lo, sigma_hi] (e.g. price
    violates arbitrage bounds).
    """
    if market_price < 0:
        raise ValueError("market_price must be non-negative")
    if T <= 0 or K <= 0 or spot <= 0:
        raise ValueError("T, K, spot must be positive")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    fn = call_price if option_type == "call" else put_price

    def f(sigma: float) -> float:
        return float(fn(spot, K, r, q, sigma, T)) - market_price

    f_lo, f_hi = f(sigma_lo), f(sigma_hi)
    if f_lo * f_hi > 0:
        raise ValueError(
            f"No implied vol in [{sigma_lo}, {sigma_hi}] for "
            f"market_price={market_price}; arb bounds violated?"
        )
    return float(brentq(f, sigma_lo, sigma_hi, xtol=tol))
