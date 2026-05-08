"""VolSurface: construction and slice access."""
import numpy as np

from cedardev.equity.vol import VolPoint, VolSurface


def test_construct_from_points():
    pts = [
        VolPoint(K=80, T=0.5, iv=0.25),
        VolPoint(K=100, T=0.5, iv=0.20),
        VolPoint(K=120, T=0.5, iv=0.22),
        VolPoint(K=100, T=1.0, iv=0.21),
    ]
    surf = VolSurface(spot=100, r=0.03, q=0.01, points=pts)
    assert len(surf.points) == 4
    assert surf.expiries() == [0.5, 1.0]


def test_slice_returns_only_matching_expiry():
    pts = [
        VolPoint(K=80, T=0.5, iv=0.25),
        VolPoint(K=100, T=0.5, iv=0.20),
        VolPoint(K=100, T=1.0, iv=0.21),
    ]
    surf = VolSurface(spot=100, r=0.03, q=0.01, points=pts)
    s = surf.slice(0.5)
    assert len(s) == 2
    assert all(p.T == 0.5 for p in s)


def test_from_arrays():
    Ks = [80, 100, 120]
    Ts = [0.5, 0.5, 0.5]
    ivs = [0.25, 0.20, 0.22]
    surf = VolSurface.from_arrays(spot=100, r=0.03, q=0.01,
                                  strikes=Ks, expiries=Ts, ivs=ivs)
    K_arr, T_arr, iv_arr = surf.as_arrays()
    np.testing.assert_array_equal(K_arr, Ks)
    np.testing.assert_array_equal(T_arr, Ts)
    np.testing.assert_array_equal(iv_arr, ivs)
