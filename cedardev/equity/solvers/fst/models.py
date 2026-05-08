"""Lévy model catalog with characteristic exponents psi(omega).

All models implement the risk-neutral martingale condition

    psi(-i) = r - q

so that S_t = S_0 * exp(X_t) yields E[S_t * exp(-(r-q)*t)] = S_0. The
generic Lévy log-price decomposition is

    X_t = (r - q + omega_corr) * t + L_t

where L_t is a pure Lévy process with characteristic exponent psi_L(omega)
and omega_corr = -psi_L(-i) is the martingale correction. The full psi(omega)
is

    psi(omega) = i*omega * (r - q + omega_corr) + psi_L(omega).

References
----------
Surkov, V. (2009). Option Pricing using Fourier Space Time-stepping
    Framework. PhD thesis, University of Toronto. SSRN 1479738.
Cont & Tankov (2004). Financial Modelling with Jump Processes. CRC.
Carr, Geman, Madan, Yor (2002). The Fine Structure of Asset Returns. JBus.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.special import gamma as _gamma  # noqa: F401  (used in CGMY)


# --- Base ------------------------------------------------------------------


@dataclass(frozen=True)
class LevyModel(ABC):
    """Abstract Lévy model. Subclasses must implement ``_psi_levy``."""

    spot: float
    r: float
    q: float

    def __post_init__(self) -> None:
        if self.spot <= 0:
            raise ValueError("spot must be positive")

    @abstractmethod
    def _psi_levy(self, omega: np.ndarray) -> np.ndarray:
        """Characteristic exponent of the pure Lévy part L_t."""

    def _martingale_correction(self) -> float:
        """omega_corr = -psi_L(-i). Computed analytically by subclasses
        when possible; fallback: evaluate at omega=-i."""
        val = self._psi_levy(np.array([-1j]))[0]
        return float(-val.real)  # imaginary part should be 0

    def psi(self, omega: np.ndarray) -> np.ndarray:
        """Full risk-neutral characteristic exponent."""
        omega = np.asarray(omega, dtype=np.complex128)
        drift = self.r - self.q + self._martingale_correction()
        return 1j * omega * drift + self._psi_levy(omega)

    def martingale_check(self) -> float:
        """Should return ``r - q`` exactly (up to floating-point)."""
        val = self.psi(np.array([-1j]))[0]
        return float(val.real)

    def variance_rate(self) -> float:
        """Var(X_t) / t = -psi''(0). Used for default FFT grid sizing.

        For models with both diffusion and jumps (Merton, Kou) the
        diffusion ``sigma`` alone underestimates total variance and
        gives a too-narrow log-price grid. This method is the right
        scale to use.
        """
        # central second difference of psi at omega=0
        h = 1e-3
        omega = np.array([-h, 0.0, h])
        psi_vals = self.psi(omega)
        second_deriv = (psi_vals[2] - 2.0 * psi_vals[1] + psi_vals[0]) / (h * h)
        return float(-second_deriv.real)

    def stdev_rate(self) -> float:
        """sqrt(variance_rate). Convenience for grid sizing."""
        return float(np.sqrt(max(self.variance_rate(), 1e-12)))


# --- 1. BSM as Lévy --------------------------------------------------------


@dataclass(frozen=True)
class BSMLevy(LevyModel):
    """Black-Scholes-Merton as a degenerate (continuous) Lévy process.

    psi_L(omega) = -0.5 * sigma^2 * omega^2
    omega_corr   = -0.5 * sigma^2    (standard Itô correction)
    """
    sigma: float = 0.2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")

    def _psi_levy(self, omega: np.ndarray) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        return -0.5 * self.sigma ** 2 * omega ** 2

    def _martingale_correction(self) -> float:
        return -0.5 * self.sigma ** 2  # so drift = r - q - 0.5*sigma^2


# --- 2. Merton Jump-Diffusion ---------------------------------------------


@dataclass(frozen=True)
class MertonJD(LevyModel):
    """Merton (1976) jump-diffusion. Jumps Y ~ Normal(mu_J, sigma_J^2).

    psi_L(omega) = -0.5*sigma^2*omega^2 + lam*(exp(i*omega*mu_J - 0.5*sigma_J^2*omega^2) - 1)
    kappa        = E[e^Y - 1] = exp(mu_J + 0.5*sigma_J^2) - 1
    omega_corr   = -0.5*sigma^2 - lam*kappa
    """
    sigma: float = 0.15
    lam: float = 0.3
    mu_j: float = -0.1
    sigma_j: float = 0.2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sigma <= 0 or self.sigma_j <= 0:
            raise ValueError("sigma and sigma_j must be positive")
        if self.lam < 0:
            raise ValueError("lam must be non-negative")

    def _kappa(self) -> float:
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j ** 2) - 1.0)

    def _psi_levy(self, omega: np.ndarray) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        diff = -0.5 * self.sigma ** 2 * omega ** 2
        jumps = self.lam * (np.exp(1j * omega * self.mu_j
                                   - 0.5 * self.sigma_j ** 2 * omega ** 2) - 1.0)
        return diff + jumps

    def _martingale_correction(self) -> float:
        return -0.5 * self.sigma ** 2 - self.lam * self._kappa()


# --- 3. Kou Double-Exponential Jump ---------------------------------------


@dataclass(frozen=True)
class Kou(LevyModel):
    """Kou (2002) double-exponential jump-diffusion.

    Jump density: p*eta1*exp(-eta1*y)*1_{y>=0} + (1-p)*eta2*exp(eta2*y)*1_{y<0}
    Requires eta1 > 1 for finite mean of e^Y.

    psi_L(omega) = -0.5*sigma^2*omega^2
                 + lam*( p*eta1/(eta1 - i*omega) + (1-p)*eta2/(eta2 + i*omega) - 1 )
    kappa        = p*eta1/(eta1-1) + (1-p)*eta2/(eta2+1) - 1
    """
    sigma: float = 0.15
    lam: float = 1.0
    p: float = 0.4
    eta1: float = 10.0
    eta2: float = 5.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if self.lam < 0:
            raise ValueError("lam must be non-negative")
        if not (0.0 <= self.p <= 1.0):
            raise ValueError("p must be in [0, 1]")
        if self.eta1 <= 1.0:
            raise ValueError("eta1 must be > 1 for finite mean")
        if self.eta2 <= 0.0:
            raise ValueError("eta2 must be > 0")

    def _kappa(self) -> float:
        return float(self.p * self.eta1 / (self.eta1 - 1.0)
                     + (1 - self.p) * self.eta2 / (self.eta2 + 1.0)
                     - 1.0)

    def _psi_levy(self, omega: np.ndarray) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        diff = -0.5 * self.sigma ** 2 * omega ** 2
        jumps = self.lam * (
            self.p * self.eta1 / (self.eta1 - 1j * omega)
            + (1 - self.p) * self.eta2 / (self.eta2 + 1j * omega)
            - 1.0
        )
        return diff + jumps

    def _martingale_correction(self) -> float:
        return -0.5 * self.sigma ** 2 - self.lam * self._kappa()


# --- 4. Variance Gamma ----------------------------------------------------


@dataclass(frozen=True)
class VarianceGamma(LevyModel):
    """Madan-Carr-Chang (1998) Variance Gamma.

    psi_L(omega) = -(1/nu) * log(1 - i*omega*theta*nu + 0.5*sigma^2*omega^2*nu)
    Constraint:  1 - theta*nu - 0.5*sigma^2*nu > 0  (finite mean of e^X).
    omega_corr   = (1/nu) * log(1 - theta*nu - 0.5*sigma^2*nu)
    """
    sigma: float = 0.2
    nu: float = 0.2
    theta: float = -0.1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sigma <= 0 or self.nu <= 0:
            raise ValueError("sigma and nu must be positive")
        check = 1.0 - self.theta * self.nu - 0.5 * self.sigma ** 2 * self.nu
        if check <= 0:
            raise ValueError("1 - theta*nu - 0.5*sigma^2*nu must be positive")

    def _psi_levy(self, omega: np.ndarray) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        arg = 1.0 - 1j * omega * self.theta * self.nu \
              + 0.5 * self.sigma ** 2 * omega ** 2 * self.nu
        return -np.log(arg) / self.nu

    def _martingale_correction(self) -> float:
        return float(np.log(1.0 - self.theta * self.nu
                            - 0.5 * self.sigma ** 2 * self.nu) / self.nu)


# --- 5. Normal Inverse Gaussian -------------------------------------------


@dataclass(frozen=True)
class NIG(LevyModel):
    """Barndorff-Nielsen (1995) Normal Inverse Gaussian.

    psi_L(omega) = delta * ( sqrt(alpha^2 - beta^2) - sqrt(alpha^2 - (beta + i*omega)^2) )
    Constraints: alpha > 0, |beta| < alpha, alpha^2 > (beta+1)^2 (finite mean of e^X), delta > 0.
    """
    alpha: float = 15.0
    beta: float = -5.0
    delta: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.alpha <= 0 or self.delta <= 0:
            raise ValueError("alpha and delta must be positive")
        if abs(self.beta) >= self.alpha:
            raise ValueError("require |beta| < alpha")
        if self.alpha ** 2 <= (self.beta + 1.0) ** 2:
            raise ValueError("require alpha^2 > (beta+1)^2 for finite e^X")

    def _psi_levy(self, omega: np.ndarray) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        a2 = self.alpha ** 2
        return self.delta * (
            np.sqrt(a2 - self.beta ** 2)
            - np.sqrt(a2 - (self.beta + 1j * omega) ** 2)
        )

    def _martingale_correction(self) -> float:
        a2 = self.alpha ** 2
        return float(self.delta * (np.sqrt(a2 - (self.beta + 1.0) ** 2)
                                   - np.sqrt(a2 - self.beta ** 2)))


# --- 6. CGMY --------------------------------------------------------------


@dataclass(frozen=True)
class CGMY(LevyModel):
    """Carr-Geman-Madan-Yor (2002).

    psi_L(omega) = C * Gamma(-Y) * ( (M - i*omega)^Y - M^Y + (G + i*omega)^Y - G^Y )
    Constraints: C > 0, G > 0, M > 1, Y in (0,1) U (1,2).
    """
    C: float = 0.1
    G: float = 5.0
    M: float = 10.0
    Y: float = 1.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.C <= 0:
            raise ValueError("C must be positive")
        if self.G <= 0:
            raise ValueError("G must be positive")
        if self.M <= 1.0:
            raise ValueError("M must be > 1 for finite mean of e^X")
        if not (0.0 < self.Y < 2.0) or abs(self.Y - 1.0) < 1e-12 \
                or abs(self.Y) < 1e-12:
            raise ValueError("Y must lie in (0,1) U (1,2)")

    def _psi_levy(self, omega: np.ndarray) -> np.ndarray:
        omega = np.asarray(omega, dtype=np.complex128)
        Y = self.Y
        coef = self.C * _gamma(-Y)
        return coef * (
            (self.M - 1j * omega) ** Y - self.M ** Y
            + (self.G + 1j * omega) ** Y - self.G ** Y
        )

    def _martingale_correction(self) -> float:
        Y = self.Y
        coef = self.C * _gamma(-Y)
        return float(-coef * (
            (self.M - 1.0) ** Y - self.M ** Y
            + (self.G + 1.0) ** Y - self.G ** Y
        ))
