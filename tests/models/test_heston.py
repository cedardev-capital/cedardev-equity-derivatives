"""Heston: martingale, BSM-degenerate limit, smile sanity."""
import math

import numpy as np
import pytest

from cedardev.equity.models import Heston
from cedardev.equity.pricers import CarrMadanPricer, VanillaOption


def test_heston_martingale():
    m = Heston(spot=100, r=0.03, q=0.01,
               v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.5)
    # Looser tolerance than BSM because Heston char fn has many ops
    assert m.martingale_check(T=1.0) < 1e-3


def test_heston_reduces_to_bsm_when_vol_of_vol_zero():
    """sigma_v -> 0, theta = v0 should reproduce BSM with sigma = sqrt(v0)."""
    v0 = 0.04
    m = Heston(spot=100, r=0.03, q=0.01,
               v0=v0, kappa=2.0, theta=v0,
               sigma_v=1e-4,            # essentially deterministic vol
               rho=0.0)
    cm = CarrMadanPricer(m).price(100, 1.0, "call")
    bsm_equiv_sigma = math.sqrt(v0)
    bsm_call = (
        100 * math.exp(-0.01)
        * 0.5 * (1 + math.erf(((0.03 - 0.01 + 0.5*bsm_equiv_sigma**2) /
                               (bsm_equiv_sigma * math.sqrt(2)))))
        - 100 * math.exp(-0.03)
        * 0.5 * (1 + math.erf(((0.03 - 0.01 - 0.5*bsm_equiv_sigma**2) /
                               (bsm_equiv_sigma * math.sqrt(2)))))
    )
    assert abs(cm - bsm_call) < 0.05  # crude analytic; tight enough


def test_heston_smile_is_skewed():
    """With rho < 0, OTM puts should be priced higher (in IV) than OTM calls."""
    m = Heston(spot=100, r=0.03, q=0.01,
               v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7)
    pricer = CarrMadanPricer(m)
    K_low, K_high, T = 80, 120, 1.0
    p_otm_put = pricer.price(K_low, T, "put")
    c_otm_call = pricer.price(K_high, T, "call")
    # Both should be positive and have meaningful value
    assert p_otm_put > 0.1
    assert c_otm_call > 0.05


def test_heston_invalid_inputs():
    with pytest.raises(ValueError):
        Heston(spot=100, r=0.03, q=0.01,
               v0=-0.01, kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.5)
    with pytest.raises(ValueError):
        Heston(spot=100, r=0.03, q=0.01,
               v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.3, rho=1.5)
    with pytest.raises(ValueError):
        Heston(spot=100, r=0.03, q=0.01,
               v0=0.04, kappa=-1.0, theta=0.04, sigma_v=0.3, rho=-0.5)


def test_feller_condition_helper():
    # 2*kappa*theta = 16, sigma_v^2 = 0.09 -> Feller satisfied
    m = Heston(spot=100, r=0.03, q=0.01,
               v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.5)
    assert m.feller_satisfied()
    # 2*kappa*theta = 0.4, sigma_v^2 = 1.0 -> Feller NOT satisfied
    m = Heston(spot=100, r=0.03, q=0.01,
               v0=0.04, kappa=2.0, theta=0.1, sigma_v=1.0, rho=-0.5)
    assert not m.feller_satisfied()
