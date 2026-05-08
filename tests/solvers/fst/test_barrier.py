"""Barrier pricer: in-out parity and degenerate cases."""
import pytest

from cedardev.equity.solvers.fst import (
    BSMLevy, FSTBarrier, FSTEuropean, MertonJD,
)


def _models():
    return [
        BSMLevy(spot=100, r=0.03, q=0.01, sigma=0.20),
        MertonJD(spot=100, r=0.03, q=0.01,
                 sigma=0.15, lam=0.3, mu_j=-0.1, sigma_j=0.2),
    ]


@pytest.mark.parametrize("model", _models())
def test_in_out_parity_up(model):
    K, T, B = 100, 1.0, 130
    eu = FSTEuropean(model, n_grid=2 ** 13).price(K, T, "call")
    bp = FSTBarrier(model, n_grid=2 ** 13, n_time=400)
    uo = bp.price(K, T, "call", B, "UO", monitoring="continuous")
    ui = bp.price(K, T, "call", B, "UI", monitoring="continuous")
    assert abs((uo + ui) - eu) < 5e-2


@pytest.mark.parametrize("model", _models())
def test_in_out_parity_down(model):
    K, T, B = 100, 1.0, 80
    eu = FSTEuropean(model, n_grid=2 ** 13).price(K, T, "put")
    bp = FSTBarrier(model, n_grid=2 ** 13, n_time=400)
    do = bp.price(K, T, "put", B, "DO", monitoring="continuous")
    di = bp.price(K, T, "put", B, "DI", monitoring="continuous")
    assert abs((do + di) - eu) < 5e-2


@pytest.mark.parametrize("model", _models())
def test_uo_zero_when_spot_already_past(model):
    # spot=100, barrier=90 for UO -> should knock out immediately
    K, T, B = 100, 1.0, 90
    bp = FSTBarrier(model, n_grid=2 ** 13, n_time=400)
    uo = bp.price(K, T, "call", B, "UO")
    assert uo == 0.0


@pytest.mark.parametrize("model", _models())
def test_discrete_geq_continuous(model):
    """Discrete monitoring should price >= continuous (less knockout)."""
    K, T, B = 100, 1.0, 130
    bp = FSTBarrier(model, n_grid=2 ** 13, n_time=400)
    cont = bp.price(K, T, "call", B, "UO", monitoring="continuous")
    disc = bp.price(K, T, "call", B, "UO",
                    monitoring="discrete", n_monitor=12)
    assert disc >= cont - 1e-3
