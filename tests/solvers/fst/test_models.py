"""Verify the martingale condition psi(-i) = r - q for every Lévy model."""
import numpy as np
import pytest

from cedardev.equity.solvers.fst import (
    BSMLevy, CGMY, Kou, MertonJD, NIG, VarianceGamma,
)


def _models():
    return [
        BSMLevy(spot=100, r=0.03, q=0.01, sigma=0.20),
        MertonJD(spot=100, r=0.03, q=0.01, sigma=0.15,
                 lam=0.3, mu_j=-0.1, sigma_j=0.2),
        Kou(spot=100, r=0.03, q=0.01, sigma=0.15,
            lam=1.0, p=0.4, eta1=10.0, eta2=5.0),
        VarianceGamma(spot=100, r=0.03, q=0.01,
                      sigma=0.2, nu=0.2, theta=-0.1),
        NIG(spot=100, r=0.03, q=0.01, alpha=15.0, beta=-5.0, delta=0.5),
        CGMY(spot=100, r=0.03, q=0.01, C=0.1, G=5.0, M=10.0, Y=1.5),
    ]


@pytest.mark.parametrize("model", _models())
def test_martingale_condition(model):
    target = model.r - model.q
    assert abs(model.martingale_check() - target) < 1e-10


@pytest.mark.parametrize("model", _models())
def test_psi_zero_at_origin(model):
    """psi(0) = 0 always."""
    val = model.psi(np.array([0.0]))[0]
    assert abs(val) < 1e-10


@pytest.mark.parametrize("model", _models())
def test_psi_real_part_nonpositive(model):
    """Real part of psi must be <= 0 for stability."""
    omega = np.linspace(-50, 50, 201)
    psi_vals = model.psi(omega)
    assert np.all(psi_vals.real <= 1e-10)
