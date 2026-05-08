"""European pricer: convergence to closed-form BSM and parity checks."""
import math

import pytest
from scipy.stats import norm

from cedardev.equity.solvers.fst import (
    BSMLevy, CGMY, FSTEuropean, Kou, MertonJD, NIG, VarianceGamma,
)


def _bsm_call(S, K, r, q, sigma, T):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def _bsm_put(S, K, r, q, sigma, T):
    return _bsm_call(S, K, r, q, sigma, T) \
        - S * math.exp(-q * T) + K * math.exp(-r * T)


# ---- BSM convergence ------------------------------------------------------


@pytest.mark.parametrize("K", [80, 100, 120])
@pytest.mark.parametrize("T", [0.25, 1.0, 2.0])
def test_bsm_call_matches_analytic(K, T):
    S, r, q, sigma = 100, 0.03, 0.01, 0.20
    model = BSMLevy(spot=S, r=r, q=q, sigma=sigma)
    pricer = FSTEuropean(model, n_grid=2 ** 13)
    fst_price = pricer.price(K, T, "call")
    analytic = _bsm_call(S, K, r, q, sigma, T)
    assert abs(fst_price - analytic) < 5e-3, f"FST={fst_price} vs BSM={analytic}"


@pytest.mark.parametrize("K", [80, 100, 120])
def test_bsm_put_matches_analytic(K):
    S, r, q, sigma, T = 100, 0.03, 0.01, 0.20, 1.0
    model = BSMLevy(spot=S, r=r, q=q, sigma=sigma)
    pricer = FSTEuropean(model, n_grid=2 ** 13)
    fst_price = pricer.price(K, T, "put")
    analytic = _bsm_put(S, K, r, q, sigma, T)
    assert abs(fst_price - analytic) < 5e-3


# ---- Put-call parity for non-BSM models -----------------------------------


def _models_for_parity():
    return [
        ("Merton",   MertonJD(spot=100, r=0.03, q=0.01,
                              sigma=0.15, lam=0.3, mu_j=-0.1, sigma_j=0.2)),
        ("Kou",      Kou(spot=100, r=0.03, q=0.01, sigma=0.15,
                         lam=1.0, p=0.4, eta1=10.0, eta2=5.0)),
        ("VG",       VarianceGamma(spot=100, r=0.03, q=0.01,
                                   sigma=0.2, nu=0.2, theta=-0.1)),
        ("NIG",      NIG(spot=100, r=0.03, q=0.01,
                         alpha=15.0, beta=-5.0, delta=0.5)),
        ("CGMY",     CGMY(spot=100, r=0.03, q=0.01,
                          C=0.1, G=5.0, M=10.0, Y=1.5)),
    ]


@pytest.mark.parametrize("name,model", _models_for_parity())
def test_put_call_parity(name, model):
    K, T = 100, 1.0
    pricer = FSTEuropean(model, n_grid=2 ** 13)
    c = pricer.price(K, T, "call")
    p = pricer.price(K, T, "put")
    parity_lhs = c - p
    parity_rhs = (model.spot * math.exp(-model.q * T)
                  - K * math.exp(-model.r * T))
    assert abs(parity_lhs - parity_rhs) < 5e-3, \
        f"{name}: parity violated: {parity_lhs} vs {parity_rhs}"


def test_kou_parity_tight_at_larger_grid():
    """Convergence sanity: Kou parity tightens with grid."""
    model = Kou(spot=100, r=0.03, q=0.01, sigma=0.15,
                lam=1.0, p=0.4, eta1=10.0, eta2=5.0)
    K, T = 100, 1.0
    pricer = FSTEuropean(model, n_grid=2 ** 14)
    c = pricer.price(K, T, "call")
    p = pricer.price(K, T, "put")
    parity_lhs = c - p
    parity_rhs = (model.spot * math.exp(-model.q * T)
                  - K * math.exp(-model.r * T))
    assert abs(parity_lhs - parity_rhs) < 1e-3


# ---- Arbitrage bounds ------------------------------------------------------


@pytest.mark.parametrize("name,model", _models_for_parity())
def test_arbitrage_bounds(name, model):
    K, T = 100, 1.0
    pricer = FSTEuropean(model, n_grid=2 ** 13)
    c = pricer.price(K, T, "call")
    lo = max(model.spot * math.exp(-model.q * T) - K * math.exp(-model.r * T), 0)
    hi = model.spot * math.exp(-model.q * T)
    assert lo - 1e-3 <= c <= hi + 1e-3
