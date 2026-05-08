"""cedardev.equity.solvers.fst — Fourier Space Time-stepping.

Option pricing under exponential-Lévy underlyings using the FST
method of Surkov (2009). The core time-step rule is

    v[m-1] = IFFT( FFT(v[m]) * exp(psi(omega) * dt) )

where psi(omega) is the characteristic exponent of the Lévy process,
available in closed form for every model in the standard catalog
(BSM, Merton, Kou, VG, NIG, CGMY) via the Lévy-Khintchine formula.

Public API
----------
Models
    BSMLevy        — Black-Scholes-Merton (degenerate Lévy)
    MertonJD       — Merton (1976) jump diffusion
    Kou            — Kou (2002) double-exponential jumps
    VarianceGamma  — Madan-Carr-Chang (1998)
    NIG            — Barndorff-Nielsen (1995) Normal Inverse Gaussian
    CGMY           — Carr-Geman-Madan-Yor (2002)

Pricers
    FSTEuropean    — vanilla European calls/puts (one-shot FFT)
    FSTAmerican    — American puts/calls via operator splitting
    FSTBarrier     — UO / DO / UI / DI barriers, continuous or discrete

Reference
---------
Surkov, V. (2009). *Option Pricing using Fourier Space Time-stepping
Framework.* PhD thesis, University of Toronto.
SSRN: https://ssrn.com/abstract=1479738
"""

from .american import FSTAmerican
from .barrier import FSTBarrier
from .european import FSTEuropean
from .models import (
    CGMY,
    NIG,
    BSMLevy,
    Kou,
    LevyModel,
    MertonJD,
    VarianceGamma,
)

__all__ = [
    "LevyModel",
    "BSMLevy",
    "MertonJD",
    "Kou",
    "VarianceGamma",
    "NIG",
    "CGMY",
    "FSTEuropean",
    "FSTAmerican",
    "FSTBarrier",
]
