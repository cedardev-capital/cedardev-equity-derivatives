"""Analytic Black-Scholes-Merton Greeks.

Returned per-call quantities, not portfolio aggregates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

from cedardev.equity.models.bsm import BlackScholes


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float          # per 1.00 vol move (i.e. per "100%")
    theta: float         # per year
    rho: float           # per 1.00 rate move


def bsm_greeks(model: BlackScholes, K: float, T: float,
               option_type: Literal["call", "put"] = "call") -> Greeks:
    """Closed-form BSM Greeks."""
    if K <= 0:
        raise ValueError("strike must be positive")
    if T <= 0:
        raise ValueError("expiry must be positive")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    S, r, q, sigma = model.spot, model.r, model.q, model.sigma
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    pdf_d1 = norm.pdf(d1)

    if option_type == "call":
        delta = float(np.exp(-q * T) * norm.cdf(d1))
        theta = float(
            -S * np.exp(-q * T) * pdf_d1 * sigma / (2 * sqrtT)
            - r * K * np.exp(-r * T) * norm.cdf(d2)
            + q * S * np.exp(-q * T) * norm.cdf(d1)
        )
        rho = float(K * T * np.exp(-r * T) * norm.cdf(d2))
    else:  # put
        delta = float(-np.exp(-q * T) * norm.cdf(-d1))
        theta = float(
            -S * np.exp(-q * T) * pdf_d1 * sigma / (2 * sqrtT)
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
            - q * S * np.exp(-q * T) * norm.cdf(-d1)
        )
        rho = float(-K * T * np.exp(-r * T) * norm.cdf(-d2))

    gamma = float(np.exp(-q * T) * pdf_d1 / (S * sigma * sqrtT))
    vega = float(S * np.exp(-q * T) * pdf_d1 * sqrtT)

    return Greeks(delta=delta, gamma=gamma, vega=vega,
                  theta=theta, rho=rho)
