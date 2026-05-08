"""SVI calibration: round-trip on synthetic data."""
import numpy as np

from cedardev.equity.calibration import fit_svi_slice
from cedardev.equity.vol import SVIParams, svi_implied_vol


def test_round_trip_synthetic():
    """Generate market quotes from a known SVI, then refit."""
    true_p = SVIParams(a=0.04, b=0.4, rho=-0.6, m=0.05, sigma=0.25)
    F, T = 100.0, 1.0
    K = np.array([60, 70, 80, 90, 100, 110, 120, 130, 140])
    k = np.log(K / F)
    iv_market = svi_implied_vol(true_p, k, T)

    fitted = fit_svi_slice(K, iv_market, T, forward=F)
    iv_fit = svi_implied_vol(fitted, k, T)

    # Recover the smile to better than 1e-6 in vol
    assert np.max(np.abs(iv_fit - iv_market)) < 1e-6


def test_fit_with_user_initial():
    true_p = SVIParams(a=0.05, b=0.3, rho=-0.4, m=0.0, sigma=0.2)
    F, T = 100.0, 0.5
    K = np.linspace(70, 130, 9)
    k = np.log(K / F)
    iv = svi_implied_vol(true_p, k, T)

    initial = SVIParams(a=0.1, b=0.5, rho=0.0, m=0.0, sigma=0.5)
    fitted = fit_svi_slice(K, iv, T, forward=F, initial=initial)
    iv_fit = svi_implied_vol(fitted, k, T)

    assert np.max(np.abs(iv_fit - iv)) < 1e-5
