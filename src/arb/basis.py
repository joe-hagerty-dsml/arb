"""Nodal basis and congestion risk.

A battery settles where it is interconnected, and a revenue study almost
always runs on a hub price because that is what is easy to get. The gap
between those two is basis, and on a congested node it is not a small
correction: it changes which hours are the spread and therefore changes the
schedule, not just the revenue.

This module keeps three things separate that are routinely collapsed:

**Basis is a difference, congestion is a cause.** Node minus hub is a
number. The congestion component published alongside the LMP says how much
of it is transmission binding rather than losses or energy. A basis that is
all loss is a stable haircut; a basis that is all congestion is an option
that pays in the hours it binds.

**Average basis is nearly useless on its own.** What a battery earns is set
by basis *in the hours it was going to move anyway*. A node can have zero
mean basis and a badly negative basis in every evening peak hour, and the
mean will tell you nothing about it.

**Congestion risk is a tail, not a variance.** Binding constraints are
intermittent and one-sided. :func:`congestion_risk` reports the tail
directly rather than a standard deviation that averages the quiet hours in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arb.markets.base import PriceSeries


def _align(a: PriceSeries, b: PriceSeries) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect two series on their timestamps.

    Reindexing by position is the usual shortcut and it is wrong across a
    daylight-saving boundary or any gap, which is exactly where basis is
    most interesting.
    """
    common, ia, ib = np.intersect1d(a.timestamps, b.timestamps, return_indices=True)
    if common.size == 0:
        raise ValueError(
            f"{a.node} and {b.node} share no timestamps; check the markets "
            f"match ({a.market} against {b.market}) and the intervals do "
            f"({a.interval_minutes} against {b.interval_minutes} minutes)"
        )
    return common, a.values[ia], b.values[ib]


@dataclass(frozen=True)
class Basis:
    """Node-minus-hub, with the congestion share that explains it."""

    timestamps: np.ndarray
    basis: np.ndarray
    node: str
    hub: str
    congestion: np.ndarray | None = None
    loss: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.timestamps.size)

    @property
    def finite(self) -> np.ndarray:
        return self.basis[np.isfinite(self.basis)]

    def summary(self) -> dict[str, float]:
        f = self.finite
        out = {
            "intervals": len(self),
            "mean": float(np.mean(f)),
            "median": float(np.median(f)),
            "p05": float(np.percentile(f, 5)),
            "p95": float(np.percentile(f, 95)),
            "share_negative": float(np.mean(f < 0)),
        }
        if self.congestion is not None:
            c = self.congestion[np.isfinite(self.congestion)]
            # How much of the basis is transmission rather than losses,
            # measured on the differences so it is a share of the thing it
            # is a share of. Variances rather than means, because a
            # two-sided congestion difference can average near zero while
            # doing all of the work.
            denom = float(np.var(f))
            out["congestion_share_of_variance"] = (
                round(min(float(np.var(c)) / denom, 1.0), 4) if denom > 0 else 0.0
            )
            out["mean_congestion_basis"] = float(np.mean(c))
        if self.loss is not None:
            lo = self.loss[np.isfinite(self.loss)]
            out["mean_loss_basis"] = float(np.mean(lo))
        return out

    def by_hour(self) -> np.ndarray:
        """Mean basis by hour of day, which is where the schedule lives."""
        hours = self.timestamps.astype("datetime64[h]").astype(int) % 24
        return np.array(
            [
                np.nanmean(self.basis[hours == h]) if np.any(hours == h) else np.nan
                for h in range(24)
            ]
        )


def nodal_basis(
    node: PriceSeries,
    hub: PriceSeries,
    *,
    components: dict[str, PriceSeries] | None = None,
    hub_components: dict[str, PriceSeries] | None = None,
) -> Basis:
    """Basis of a node against a hub, decomposed where the parts are known.

    Basis is a *difference*, so it decomposes into differences:

    ``basis = (MCE_node - MCE_hub) + (MCC_node - MCC_hub) + (MCL_node - MCL_hub)``

    The energy component is system-wide and cancels, leaving congestion and
    losses. Attributing basis to the node's own congestion *level* instead
    is wrong in a way that is easy to miss, because the node is congested
    relative to the reference bus and so is the hub - on NP15 that
    mis-attribution reports a congestion share of 3.8, which is a share of
    nothing.
    """
    ts, node_v, hub_v = _align(node, hub)
    congestion = loss = None
    if components and hub_components:
        for tag, slot in (("congestion", "congestion"), ("loss", "loss")):
            if tag in components and tag in hub_components:
                _, n, h = _align(components[tag], hub_components[tag])
                if slot == "congestion":
                    congestion = n - h
                else:
                    loss = n - h
    elif components:
        # Without the hub's own components the difference cannot be formed,
        # so the decomposition is withheld rather than approximated.
        congestion = loss = None
    return Basis(
        timestamps=ts,
        basis=node_v - hub_v,
        node=node.node,
        hub=hub.node,
        congestion=congestion,
        loss=loss,
    )


def congestion_risk(basis: Basis, *, alpha: float = 0.95) -> dict[str, float]:
    """The tail of the basis distribution, from a battery's point of view.

    Reported on the *adverse* side, which for a discharging asset is basis
    below the hub. A symmetric spread statistic hides that asymmetry, and
    binding constraints are not symmetric.
    """
    if not 0.5 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0.5, 1), got {alpha}")
    f = basis.finite
    var = float(np.percentile(f, 100 * (1 - alpha)))
    tail = f[f <= var]
    return {
        "alpha": alpha,
        "var": var,
        "cvar": float(np.mean(tail)) if tail.size else var,
        "worst": float(np.min(f)),
        "hours_below_hub": float(np.mean(f < 0)),
        # What a persistent haircut would have to be to cost the same as
        # the tail does, which is the number a pro forma can actually use.
        "tail_equivalent_haircut": float(np.mean(np.minimum(f, 0.0))),
    }


def basis_adjusted(hub: PriceSeries, basis: Basis) -> PriceSeries:
    """Hub prices moved to the node, for a dispatch run that settles there.

    The point of doing it this way rather than loading the node directly is
    that a study can hold the forecast fixed and vary only the settlement
    location, which separates the value of the forecast from the value of
    the interconnection.
    """
    _, ia, ib = np.intersect1d(hub.timestamps, basis.timestamps, return_indices=True)
    if ia.size == 0:
        raise ValueError(f"{hub.node} and the basis series to {basis.node} share no timestamps")
    return PriceSeries(
        timestamps=hub.timestamps[ia],
        values=hub.values[ia] + basis.basis[ib],
        interval_minutes=hub.interval_minutes,
        iso=hub.iso,
        node=basis.node,
        product=hub.product,
        market=hub.market,
        units=hub.units,
        source=f"{hub.node} plus basis to {basis.node}",
    )
