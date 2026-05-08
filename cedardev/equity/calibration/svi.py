"""SVI slice calibration.

Fit a single-expiry SVI smile to (K, iv) market quotes using nonlinear
least squares on total variance.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from cedardev.equity.vol.svi import SVIParams, svi_total_variance


def fit_svi_slice(
    K: np.ndarray,
    iv: np.ndarray,
    T: float,
    forward: float,
    initial: SVIParams | None = None,
) -> SVIParams:
    """Fit raw SVI parameters to a single expiry.

    Parameters
    ----------
    K        : strikes (1D array)
    iv       : market implied vols at those strikes
    T        : year-fraction to expiry (positive scalar)
    forward  : forward price F = S0 * exp((r - q)*T) used to compute
               log-moneyness k = log(K / forward)
    initial  : starting parameters; if None, a sensible default is used

    Returns
    -------
    Best-fit SVIParams.
    """
    K = np.asarray(K, dtype=float)
    iv = np.asarray(iv, dtype=float)
    if K.shape != iv.shape:
        raise ValueError("K and iv must have the same shape")
    if T <= 0:
        raise ValueError("T must be positive")
    if forward <= 0:
        raise ValueError("forward must be positive")

    k = np.log(K / forward)
    target_omega = (iv ** 2) * T

    if initial is None:
        # ATM total variance ≈ a + b*sigma*sqrt(1-rho^2)
        atm_idx = int(np.argmin(np.abs(k)))
        atm_omega = float(target_omega[atm_idx])
        initial = SVIParams(a=0.5 * atm_omega, b=0.1, rho=-0.5,
                            m=0.0, sigma=0.2)

    x0 = np.array([initial.a, initial.b, initial.rho,
                   initial.m, initial.sigma])

    # Bounds: a in (-inf, inf); b >= 0; rho in (-1, 1); m in (-inf, inf); sigma > 0
    bounds_lo = np.array([-np.inf, 0.0, -0.999, -np.inf, 1e-6])
    bounds_hi = np.array([+np.inf, np.inf, +0.999, +np.inf, np.inf])

    def residuals(x: np.ndarray) -> np.ndarray:
        a, b, rho, m, sigma = x
        params = SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma)
        omega = svi_total_variance(params, k)
        return omega - target_omega

    result = least_squares(residuals, x0, bounds=(bounds_lo, bounds_hi),
                           method="trf", max_nfev=2000)

    a, b, rho, m, sigma = result.x
    fitted = SVIParams(a=float(a), b=float(b), rho=float(rho),
                       m=float(m), sigma=float(sigma))

    # Soft positivity check; if violated by tiny epsilon, nudge a
    floor = fitted.a + fitted.b * fitted.sigma * np.sqrt(1.0 - fitted.rho ** 2)
    if floor < 0:
        fitted = SVIParams(a=fitted.a - floor, b=fitted.b,
                           rho=fitted.rho, m=fitted.m, sigma=fitted.sigma)

    return fitted
