"""Implied vol root finder: round-trip and edge cases."""
import pytest

from cedardev.equity.models import BlackScholes
from cedardev.equity.vol import implied_vol


def test_round_trip_call():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.27)
    px = m.price(K=100, T=1.0, option_type="call")
    iv = implied_vol(px, spot=100, K=100, r=0.03, q=0.01, T=1.0,
                     option_type="call")
    assert abs(iv - 0.27) < 1e-6


def test_round_trip_put_with_skew():
    for sigma in (0.15, 0.30, 0.55):
        m = BlackScholes(spot=100, r=0.05, q=0.0, sigma=sigma)
        px = m.price(K=80, T=0.5, option_type="put")
        iv = implied_vol(px, spot=100, K=80, r=0.05, q=0.0, T=0.5,
                         option_type="put")
        assert abs(iv - sigma) < 1e-6


def test_arbitrage_violation_raises():
    # call price below intrinsic should raise
    with pytest.raises(ValueError):
        implied_vol(market_price=0.0, spot=100, K=50, r=0.0, q=0.0,
                    T=1.0, option_type="call")


def test_negative_price_raises():
    with pytest.raises(ValueError):
        implied_vol(market_price=-1.0, spot=100, K=100, r=0.0, q=0.0,
                    T=1.0, option_type="call")
