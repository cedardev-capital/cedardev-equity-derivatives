"""Market curves: discount factor and forward calculation."""
import math

from cedardev.equity.market import DiscountCurve, DividendCurve, forward


def test_discount_factor_flat():
    dc = DiscountCurve(r=0.03)
    df = dc.discount_factor(2.0)
    assert abs(df - math.exp(-0.03 * 2.0)) < 1e-12


def test_dividend_factor_flat():
    div = DividendCurve(q=0.015)
    df = div.discount_factor(0.5)
    assert abs(df - math.exp(-0.015 * 0.5)) < 1e-12


def test_forward_calculation():
    dc = DiscountCurve(r=0.05)
    div = DividendCurve(q=0.02)
    F = forward(spot=100, T=1.0, disc=dc, div=div)
    assert abs(F - 100 * math.exp(0.05 - 0.02)) < 1e-10
