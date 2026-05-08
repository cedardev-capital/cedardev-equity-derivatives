"""Low-level Black-Scholes-Merton formulas.

Vectorized helpers for d1/d2, call/put prices, and the standard normal
CDF/PDF. These are the building blocks for both the BSM model class
and the analytic Greeks module. All functions accept scalar or array
inputs and broadcast.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def d1(S, K, r, q, sigma, T):
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    T = np.asarray(T, dtype=float)
    return (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) \
        / (sigma * np.sqrt(T))


def d2(S, K, r, q, sigma, T):
    return d1(S, K, r, q, sigma, T) - np.asarray(sigma) * np.sqrt(np.asarray(T))


def call_price(S, K, r, q, sigma, T):
    """European call price under BSM."""
    S, K, T = map(lambda x: np.asarray(x, dtype=float), (S, K, T))
    sigma = np.asarray(sigma, dtype=float)
    # T -> 0 limit: intrinsic
    eps = 1e-14
    Tsafe = np.where(T > eps, T, eps)
    sigsafe = np.where(sigma > eps, sigma, eps)
    d1_ = (np.log(S / K) + (r - q + 0.5 * sigsafe ** 2) * Tsafe) \
        / (sigsafe * np.sqrt(Tsafe))
    d2_ = d1_ - sigsafe * np.sqrt(Tsafe)
    px = S * np.exp(-q * Tsafe) * norm.cdf(d1_) \
        - K * np.exp(-r * Tsafe) * norm.cdf(d2_)
    intrinsic = np.maximum(S - K, 0.0)
    return np.where(T > eps, px, intrinsic)


def put_price(S, K, r, q, sigma, T):
    """European put price under BSM (via parity)."""
    S, K, T = map(lambda x: np.asarray(x, dtype=float), (S, K, T))
    return call_price(S, K, r, q, sigma, T) \
        - S * np.exp(-q * T) + K * np.exp(-r * T)
