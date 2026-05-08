"""BlackScholes model: parity, intrinsic, monotonicity."""
import math

import pytest

from cedardev.equity.models import BlackScholes


def test_call_put_parity():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    K, T = 100, 1.0
    c = m.price(K, T, "call")
    p = m.price(K, T, "put")
    parity_lhs = c - p
    parity_rhs = m.spot * math.exp(-m.q * T) - K * math.exp(-m.r * T)
    assert abs(parity_lhs - parity_rhs) < 1e-10


def test_arbitrage_bounds():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    for K in [50, 100, 150]:
        c = m.price(K, 1.0, "call")
        lo = max(m.spot * math.exp(-m.q) - K * math.exp(-m.r), 0)
        hi = m.spot * math.exp(-m.q)
        assert lo - 1e-10 <= c <= hi + 1e-10


def test_call_monotone_in_sigma():
    K, T = 100, 1.0
    prices = [BlackScholes(100, 0.03, 0.01, sigma).price(K, T, "call")
              for sigma in [0.10, 0.20, 0.30, 0.40]]
    for a, b in zip(prices, prices[1:]):
        assert a < b


def test_invalid_inputs():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    with pytest.raises(ValueError):
        m.price(0, 1.0, "call")
    with pytest.raises(ValueError):
        m.price(100, 0, "call")
    with pytest.raises(ValueError):
        m.price(100, 1.0, "straddle")  # type: ignore[arg-type]


def test_char_function_martingale():
    m = BlackScholes(spot=100, r=0.03, q=0.01, sigma=0.20)
    assert m.martingale_check(T=1.0) < 1e-8
