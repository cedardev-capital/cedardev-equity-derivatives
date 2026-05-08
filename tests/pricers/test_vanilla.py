"""VanillaOption: dispatch logic and Carr-Madan correctness."""
import pytest

from cedardev.equity.models import BlackScholes, Heston
from cedardev.equity.pricers import CarrMadanPricer, VanillaOption


def test_vanilla_dispatches_to_bsm_analytic():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    opt = VanillaOption(strike=100, expiry=1.0, option_type="call")
    px = opt.price(m)
    direct = m.price(100, 1.0, "call")
    assert abs(px - direct) < 1e-12


def test_vanilla_dispatches_to_carrmadan_for_heston():
    m = Heston(spot=100, r=0.03, q=0.01,
               v0=0.04, kappa=2.0, theta=0.04, sigma_v=0.3, rho=-0.5)
    opt = VanillaOption(strike=100, expiry=1.0, option_type="call")
    px = opt.price(m)
    cm = CarrMadanPricer(m).price(100, 1.0, "call")
    assert abs(px - cm) < 1e-12


def test_carrmadan_matches_bsm_analytic():
    """Carr-Madan should reproduce BSM closed form to ~1e-3."""
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    cm = CarrMadanPricer(m, n=2 ** 12)
    for K in [80, 100, 120]:
        analytic = m.price(K, 1.0, "call")
        fft = cm.price(K, 1.0, "call")
        assert abs(analytic - fft) < 5e-3, f"K={K}: {analytic} vs {fft}"


def test_carrmadan_put_via_parity():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    cm = CarrMadanPricer(m)
    fft_put = cm.price(100, 1.0, "put")
    analytic_put = m.price(100, 1.0, "put")
    assert abs(fft_put - analytic_put) < 5e-3


def test_invalid_vanilla():
    with pytest.raises(ValueError):
        VanillaOption(strike=0, expiry=1.0)
    with pytest.raises(ValueError):
        VanillaOption(strike=100, expiry=-1.0)
    with pytest.raises(ValueError):
        VanillaOption(strike=100, expiry=1.0, option_type="straddle")  # type: ignore[arg-type]
