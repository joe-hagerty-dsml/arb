"""Ancillary service products.

ERCOT defaults are provided because that is where most merchant storage
revenue currently sits, but the products are data, not code: any market's
reserve products can be expressed as a direction, a duration requirement, and
a clearing price.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Direction = Literal["up", "down"]


@dataclass(frozen=True)
class AncillaryProduct:
    """A reserve product the battery can sell capacity into.

    Parameters
    ----------
    name:
        Product identifier, used as the key for its price series.
    direction:
        ``"up"`` products require the ability to inject (or stop charging);
        ``"down"`` products require the ability to absorb.
    duration_h:
        Hours of sustained deployment the award must be backed by. This is the
        constraint that stops a short-duration battery from selling reserve it
        physically cannot deliver - the most common way AS revenue is
        overstated.
    deploy_fraction:
        Expected energy actually deployed per MW of award, as a fraction of
        ``duration_h``. Regulation deploys continuously; contingency reserve
        almost never deploys.
    """

    name: str
    direction: Direction
    duration_h: float
    deploy_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")
        if self.duration_h <= 0:
            raise ValueError("duration_h must be positive")
        if not 0.0 <= self.deploy_fraction <= 1.0:
            raise ValueError("deploy_fraction must lie in [0, 1]")


# ERCOT's current storage-relevant stack.
ERCOT_PRODUCTS: tuple[AncillaryProduct, ...] = (
    AncillaryProduct("regup", "up", duration_h=1.0, deploy_fraction=0.15),
    AncillaryProduct("regdn", "down", duration_h=1.0, deploy_fraction=0.15),
    AncillaryProduct("rrs", "up", duration_h=1.0, deploy_fraction=0.02),
    AncillaryProduct("ecrs", "up", duration_h=2.0, deploy_fraction=0.05),
    AncillaryProduct("nonspin", "up", duration_h=4.0, deploy_fraction=0.01),
)


@dataclass
class AncillaryPrices:
    """Hourly clearing prices in $/MW-h, keyed by product name."""

    prices: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        lengths = {len(v) for v in self.prices.values()}
        if len(lengths) > 1:
            raise ValueError(f"all product price series must share a length, got {lengths}")

    @property
    def n_periods(self) -> int:
        return len(next(iter(self.prices.values()))) if self.prices else 0

    def get(self, name: str, n: int) -> np.ndarray:
        """Price series for ``name``, or zeros when the product is not traded."""
        arr = self.prices.get(name)
        if arr is None:
            return np.zeros(n)
        arr = np.asarray(arr, dtype=float)
        if len(arr) != n:
            raise ValueError(f"{name} prices have length {len(arr)}, expected {n}")
        return arr

    @classmethod
    def zeros(cls, products: tuple[AncillaryProduct, ...], n: int) -> AncillaryPrices:
        return cls({p.name: np.zeros(n) for p in products})
