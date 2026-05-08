"""SVI: validation and basic shape sanity."""
import numpy as np
import pytest

from cedardev.equity.vol import (
    SVIParams, svi_implied_vol, svi_total_variance,
)


def test_svi_validate_ok():
    p = SVIParams(a=0.04, b=0.1, rho=-0.5, m=0.0, sigma=0.2)
    p.validate()


def test_svi_validate_rejects_negative_b():
    with pytest.raises(ValueError):
        SVIParams(a=0.04, b=-0.1, rho=-0.5, m=0.0, sigma=0.2).validate()


def test_svi_validate_rejects_rho_out_of_bounds():
    with pytest.raises(ValueError):
        SVIParams(a=0.04, b=0.1, rho=1.5, m=0.0, sigma=0.2).validate()


def test_svi_total_variance_at_atm():
    p = SVIParams(a=0.04, b=0.0, rho=0.0, m=0.0, sigma=0.2)
    # b=0 -> omega(k) = a everywhere
    omega = svi_total_variance(p, np.array([-0.5, 0.0, 0.5]))
    assert all(abs(omega - 0.04) < 1e-12)


def test_svi_implied_vol_positive():
    p = SVIParams(a=0.04, b=0.1, rho=-0.5, m=0.0, sigma=0.2)
    k = np.linspace(-1.0, 1.0, 21)
    iv = svi_implied_vol(p, k, T=1.0)
    assert all(iv > 0)


def test_svi_smile_curvature():
    """Standard SVI with rho<0 should give higher iv on the put wing."""
    p = SVIParams(a=0.04, b=0.5, rho=-0.7, m=0.0, sigma=0.3)
    iv_put_wing = svi_implied_vol(p, np.array([-0.3]), T=1.0)[0]
    iv_call_wing = svi_implied_vol(p, np.array([+0.3]), T=1.0)[0]
    assert iv_put_wing > iv_call_wing
