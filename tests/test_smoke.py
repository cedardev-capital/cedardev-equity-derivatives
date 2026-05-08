"""Smoke test: verify version and core imports."""

import cedardev.equity as eq


def test_version():
    assert eq.__version__ == "0.5.0"


def test_track_a_imports():
    from cedardev.equity.models import BlackScholes, Heston, Model
    from cedardev.equity.pricers import CarrMadanPricer, VanillaOption
    from cedardev.equity.greeks import bsm_greeks, numerical_greeks, Greeks
    from cedardev.equity.vol import (
        SVIParams, VolPoint, VolSurface,
        implied_vol, svi_implied_vol, svi_total_variance,
    )
    from cedardev.equity.calibration import fit_svi_slice
    from cedardev.equity.market import DiscountCurve, DividendCurve, forward

    assert all(x is not None for x in (
        Model, BlackScholes, Heston,
        VanillaOption, CarrMadanPricer,
        bsm_greeks, numerical_greeks, Greeks,
        SVIParams, VolPoint, VolSurface,
        implied_vol, svi_implied_vol, svi_total_variance,
        fit_svi_slice,
        DiscountCurve, DividendCurve, forward,
    ))


def test_track_b_still_works():
    from cedardev.equity.solvers.fst import (
        FSTAmerican, FSTBarrier, FSTEuropean,
        BSMLevy, CGMY, Kou, MertonJD, NIG, VarianceGamma,
    )
    assert all(x is not None for x in (
        FSTEuropean, FSTAmerican, FSTBarrier,
        BSMLevy, MertonJD, Kou, VarianceGamma, NIG, CGMY,
    ))
