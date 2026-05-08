"""American pricer: early exercise premium >= 0 and sanity checks."""
import pytest

from cedardev.equity.solvers.fst import (
    BSMLevy, FSTAmerican, FSTEuropean, Kou, MertonJD,
)


def _models():
    return [
        BSMLevy(spot=100, r=0.05, q=0.0, sigma=0.20),
        MertonJD(spot=100, r=0.05, q=0.0,
                 sigma=0.15, lam=0.3, mu_j=-0.1, sigma_j=0.2),
        Kou(spot=100, r=0.05, q=0.0, sigma=0.15,
            lam=1.0, p=0.4, eta1=10.0, eta2=5.0),
    ]


@pytest.mark.parametrize("model", _models())
def test_american_put_ge_european_put(model):
    K, T = 100, 1.0
    eu = FSTEuropean(model, n_grid=2 ** 13).price(K, T, "put")
    am = FSTAmerican(model, n_grid=2 ** 13, n_time=300).price(K, T, "put")
    assert am >= eu - 1e-4, f"American put {am} < European put {eu}"


@pytest.mark.parametrize("model", _models())
def test_american_put_ge_intrinsic(model):
    K, T = 110, 1.0          # in-the-money put
    am = FSTAmerican(model, n_grid=2 ** 13, n_time=300).price(K, T, "put")
    intrinsic = max(K - model.spot, 0.0)
    assert am >= intrinsic - 1e-3


def test_american_call_equals_european_call_when_no_dividend():
    """Classical result: with q=0, American call = European call."""
    model = BSMLevy(spot=100, r=0.05, q=0.0, sigma=0.20)
    K, T = 100, 1.0
    eu = FSTEuropean(model, n_grid=2 ** 13).price(K, T, "call")
    am = FSTAmerican(model, n_grid=2 ** 13, n_time=300).price(K, T, "call")
    assert abs(am - eu) < 1e-2
