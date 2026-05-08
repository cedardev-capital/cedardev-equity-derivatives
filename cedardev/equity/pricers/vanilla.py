"""VanillaOption — single entry point for European pricing.

Dispatches to the most natural method for each model:

- ``BlackScholes``  -> closed-form (analytic)
- anything else with a char function -> Carr-Madan FFT
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cedardev.equity.models.base import Model
from cedardev.equity.models.bsm import BlackScholes

from .carrmadan import CarrMadanPricer


_OptType = Literal["call", "put"]


@dataclass(frozen=True)
class VanillaOption:
    strike: float
    expiry: float
    option_type: _OptType = "call"

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError("strike must be positive")
        if self.expiry <= 0:
            raise ValueError("expiry must be positive")
        if self.option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")

    def price(self, model: Model) -> float:
        """Price under ``model``. Picks the best available method."""
        if isinstance(model, BlackScholes):
            return model.price(self.strike, self.expiry, self.option_type)
        # generic char-function model
        return CarrMadanPricer(model).price(self.strike, self.expiry,
                                            self.option_type)
