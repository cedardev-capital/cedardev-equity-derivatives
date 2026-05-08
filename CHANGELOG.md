# Changelog

All notable changes to this project will be documented in this file. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.5.0] — 2026-05-08

### Added — Track A: core analytics surface

- **Models** (`cedardev.equity.models`):
  - `BlackScholes` — closed-form European pricing + characteristic function.
  - `Heston` (Albrecher "Little Trap" form) — characteristic function for
    stochastic volatility, with `feller_satisfied()` diagnostic.
  - `Model` ABC with shared `char_function(omega, T)` interface.
- **Pricers** (`cedardev.equity.pricers`):
  - `CarrMadanPricer` — FFT pricer that works on any model exposing
    `char_function` (Heston, BSM-equiv, etc.). Composite Simpson 1/3
    weights for the FFT integral.
  - `VanillaOption` — single entry point that dispatches to closed-form
    for BSM and Carr-Madan otherwise.
- **Greeks** (`cedardev.equity.greeks`):
  - `bsm_greeks` — analytic delta, gamma, vega, theta, rho for BSM.
  - `numerical_greeks` — central-difference Greeks for any Model.
- **Vol** (`cedardev.equity.vol`):
  - `implied_vol` — Brent root finder solving BS = market.
  - `VolSurface` / `VolPoint` — flat container for market quotes.
  - `SVIParams`, `svi_total_variance`, `svi_implied_vol` — Gatheral 2004
    raw SVI parameterization, with positivity checks.
- **Calibration** (`cedardev.equity.calibration`):
  - `fit_svi_slice` — least-squares calibration of raw SVI to a single
    expiry's market quotes; bounds-aware via scipy `least_squares`.
- **Market** (`cedardev.equity.market`):
  - `DiscountCurve`, `DividendCurve` (flat for now, extensible).
  - `forward(spot, T, disc, div)` — `S * exp((r - q) * T)`.
- **Utils** (`cedardev.equity.utils`):
  - `bs_formulas` — vectorized `d1`, `d2`, `call_price`, `put_price`.

### Tests

98 tests, all passing. Highlights:

- BSM put-call parity to 1e-10; arbitrage bounds; sigma monotonicity.
- BSM analytic Greeks identities (e.g. `call_delta - put_delta = exp(-q*T)`,
  gamma/vega same for call & put). Numerical Greeks agree with analytic
  to 5e-3 or better.
- Heston martingale condition; reduces to BSM in `sigma_v -> 0` limit;
  smile is skewed in expected direction with `rho < 0`.
- Carr-Madan reproduces BSM analytic to 5e-3 across strikes.
- Implied vol round-trips to 1e-6 for a range of vols (15% - 55%).
- SVI parameter validation; smile shape; calibration round-trips on
  synthetic data to 1e-6 in vol.
- Discount/dividend curves and forward calculation.

### Fixed

- Carr-Madan Simpson weight pattern (was `[3, 2, 4, 2, ...]`, now correctly
  `[1, 4, 2, 4, 2, ..., 4, 2]` in `eta/3` units).

## [0.4.0] — 2026-05-08

### Added — Track B: FST solver buildout

- **Lévy catalog** with closed-form characteristic exponents under the
  risk-neutral martingale condition `psi(-i) = r - q`:
  - `BSMLevy`, `MertonJD`, `Kou`, `VarianceGamma`, `NIG`, `CGMY`.
- **FST engine** (`_engine.py`) — single-step + multi-step kernels.
- **FST grid utilities** (`_grid.py`) — power-of-two log-price grid
  centered on spot, with default sizing heuristic. Default grid range
  set to `k=15` standard deviations to handle heavy-tailed Lévy models.
- **`FSTEuropean`** — single-step (one-shot FFT) European pricing.
- **`FSTAmerican`** — operator-splitting American pricer.
- **`FSTBarrier`** — UO / DO / UI / DI barriers, continuous and
  discrete monitoring, with rebate support.
- `LevyModel.variance_rate()` and `stdev_rate()` methods derive the
  effective process variance from `psi''(0)` for grid sizing.

### Tests

- Martingale condition `psi(-i) = r - q` for all six Lévy models.
- BSM convergence (FST recovers the closed form within 5e-3).
- Put-call parity for all non-BSM Lévy models (to 5e-3).
- Arbitrage bounds on call prices.
- American >= European; American call = European call when q = 0.
- Barrier in-out parity (UO + UI = vanilla; DO + DI = vanilla).
- Discrete monitoring >= continuous monitoring.

## [0.3.0] — Prior session

- Package scaffold; preliminary FST `BSMLevy` + `FSTEuropean`.
