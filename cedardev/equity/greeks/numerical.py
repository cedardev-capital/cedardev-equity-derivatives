"""Generic numerical Greeks via central finite differences.

Works for any model that VanillaOption can price (BSM, Heston, etc.).
For models with closed-form analytic Greeks (BSM), prefer
``cedardev.equity.greeks.analytic.bsm_greeks``.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

from cedardev.equity.models.base import Model
from cedardev.equity.pricers.vanilla import VanillaOption

from .analytic import Greeks


def numerical_greeks(
    model: Model,
    K: float,
    T: float,
    option_type: Literal["call", "put"] = "call",
    h_spot: float = 0.01,         # 1% bump in spot
    h_sigma_or_v0: float = 1e-3,  # bump for vol-like parameter
    h_t: float = 1e-3,            # year fraction bump for theta
    h_r: float = 1e-4,            # 1bp bump for rho
) -> Greeks:
    """Central-difference Greeks. Vega is computed for ``sigma`` (BSM)
    or ``v0`` (Heston-like) — whichever attribute exists."""
    opt = VanillaOption(K, T, option_type)
    px = opt.price(model)

    # Delta and gamma: bump spot
    sup = replace(model, spot=model.spot * (1.0 + h_spot))
    sdn = replace(model, spot=model.spot * (1.0 - h_spot))
    p_up = opt.price(sup)
    p_dn = opt.price(sdn)
    dS = model.spot * h_spot
    delta = (p_up - p_dn) / (2.0 * dS)
    gamma = (p_up - 2.0 * px + p_dn) / (dS ** 2)

    # Vega: bump sigma (BSM) or v0 (Heston). For v0, vega is per-variance.
    if hasattr(model, "sigma"):
        v_up = replace(model, sigma=getattr(model, "sigma") + h_sigma_or_v0)
        v_dn = replace(model, sigma=getattr(model, "sigma") - h_sigma_or_v0)
        vega = (opt.price(v_up) - opt.price(v_dn)) / (2.0 * h_sigma_or_v0)
    elif hasattr(model, "v0"):
        v_up = replace(model, v0=getattr(model, "v0") + h_sigma_or_v0)
        v_dn = replace(model, v0=max(getattr(model, "v0") - h_sigma_or_v0, 1e-8))
        vega = (opt.price(v_up) - opt.price(v_dn)) / (2.0 * h_sigma_or_v0)
    else:
        vega = float("nan")

    # Theta: bump expiry (note sign convention: -dV/dT for "time decay")
    if T > h_t * 2:
        opt_up = VanillaOption(K, T + h_t, option_type)
        opt_dn = VanillaOption(K, T - h_t, option_type)
        theta = -(opt_up.price(model) - opt_dn.price(model)) / (2.0 * h_t)
    else:
        theta = float("nan")

    # Rho: bump r
    r_up = replace(model, r=model.r + h_r)
    r_dn = replace(model, r=model.r - h_r)
    rho = (opt.price(r_up) - opt.price(r_dn)) / (2.0 * h_r)

    return Greeks(delta=float(delta), gamma=float(gamma),
                  vega=float(vega), theta=float(theta), rho=float(rho))
