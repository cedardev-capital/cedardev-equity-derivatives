"""Greeks: analytic identities and numerical-vs-analytic agreement."""
import pytest

from cedardev.equity.greeks import bsm_greeks, numerical_greeks
from cedardev.equity.models import BlackScholes


def test_bsm_atm_call_delta_around_half():
    m = BlackScholes(spot=100, r=0.0, q=0.0, sigma=0.20)
    g = bsm_greeks(m, K=100, T=1.0, option_type="call")
    # ATM forward call delta ~ 0.54 for sigma*sqrt(T) = 0.2
    assert 0.5 < g.delta < 0.6


def test_bsm_atm_put_delta_around_minus_half():
    m = BlackScholes(spot=100, r=0.0, q=0.0, sigma=0.20)
    g = bsm_greeks(m, K=100, T=1.0, option_type="put")
    assert -0.5 < g.delta < -0.4


def test_call_put_delta_difference():
    """call_delta - put_delta should equal exp(-q*T)."""
    import math
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    gc = bsm_greeks(m, K=100, T=1.0, option_type="call")
    gp = bsm_greeks(m, K=100, T=1.0, option_type="put")
    assert abs((gc.delta - gp.delta) - math.exp(-0.01)) < 1e-10


def test_gamma_same_for_call_and_put():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    gc = bsm_greeks(m, K=100, T=1.0, option_type="call")
    gp = bsm_greeks(m, K=100, T=1.0, option_type="put")
    assert abs(gc.gamma - gp.gamma) < 1e-12


def test_vega_same_for_call_and_put():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    gc = bsm_greeks(m, K=100, T=1.0, option_type="call")
    gp = bsm_greeks(m, K=100, T=1.0, option_type="put")
    assert abs(gc.vega - gp.vega) < 1e-12


def test_numerical_greeks_match_analytic_bsm():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    a = bsm_greeks(m, K=100, T=1.0, option_type="call")
    n = numerical_greeks(m, K=100, T=1.0, option_type="call")
    assert abs(a.delta - n.delta) < 5e-4
    assert abs(a.gamma - n.gamma) < 5e-4
    assert abs(a.vega - n.vega) < 5e-3
    assert abs(a.theta - n.theta) < 5e-2
    assert abs(a.rho - n.rho) < 5e-3
