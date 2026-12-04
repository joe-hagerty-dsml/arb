"""The numbers a storage asset is actually judged on.

Raw revenue is close to meaningless on its own: it scales with the asset, with
the year, and with the market, so two numbers from two studies cannot be
compared. Everything here is normalized by something - by what a perfect
forecast would have earned, by nameplate, by the spread that was available -
so that a figure can be quoted without a paragraph of context attached.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arb.battery import BatterySpec

__all__ = [
    "capture_rate",
    "tb_spread",
    "equivalent_full_cycles",
    "realized_round_trip",
    "RevenueStack",
    "annualize",
]

HOURS_PER_YEAR = 8760.0


def capture_rate(realized_revenue: float, perfect_foresight_revenue: float) -> float:
    """Fraction of perfect-foresight revenue a strategy achieved.

    Reported per month and per ISO. A strategy scoring 0.85 in ERCOT is
    saying something precise; a strategy reporting raw dollars is not.

    The denominator must come from the *same* physics, the same degradation
    assumption and the same inventory position - an oracle that starts with a
    full battery when the policy did not will make capture rate exceed 100%,
    which is the usual sign that the comparison is not like for like.
    """
    if perfect_foresight_revenue <= 0:
        raise ValueError("perfect-foresight revenue must be positive to normalize against")
    return float(realized_revenue / perfect_foresight_revenue)


def tb_spread(
    prices: np.ndarray,
    duration_h: int = 2,
    *,
    periods_per_day: int = 24,
    round_trip: float = 1.0,
) -> float:
    """The TB*n* benchmark: mean daily top-minus-bottom spread, in USD/MWh.

    TB2 and TB4 are how the storage industry quotes market opportunity -
    "ERCOT West TB4 was $78/MWh in 2023" - and they are computed by sorting
    each day's prices, averaging the ``duration_h`` highest and the
    ``duration_h`` lowest, and taking the difference.

    Two things to know before using it as a benchmark:

    **It is an upper bound, and a loose one.** It assumes perfect foresight,
    ignores state-of-charge continuity across days, ignores power limits
    within an hour, and by default ignores round-trip efficiency. Pass
    ``round_trip=spec.round_trip`` for the efficiency-adjusted version, which
    charges the buy leg at :math:`1/\\eta`, since delivering one megawatt-hour
    requires buying :math:`1/\\eta` of them.

    The size of that adjustment is :math:`p_{\\text{low}}(1/\\eta - 1)` - it
    scales with the *charging price*, not with the spread. At a $25 charging
    price and 85% round trip it removes $4.4/MWh; at a $2 charging price it
    removes $0.35, because cheap energy is cheap even after losses. A market
    whose bottom hours are near zero is barely affected, and one whose bottom
    hours are expensive is affected a great deal, which is itself a useful
    thing to know about a market.

    **It is not a capture-rate denominator.** TB*n* and the perfect-foresight
    LP answer different questions: TB*n* asks what the price shape offered,
    the LP asks what this battery could have taken from it. Use TB*n* to
    compare *markets*, and :func:`capture_rate` to compare *strategies*.
    """
    p = np.asarray(prices, dtype=float).ravel()
    if duration_h < 1:
        raise ValueError("duration_h must be at least one period")
    if periods_per_day < 2 * duration_h:
        raise ValueError(
            f"a {periods_per_day}-period day cannot hold {duration_h} top and "
            f"{duration_h} bottom periods without overlap"
        )
    if not 0.0 < round_trip <= 1.0:
        raise ValueError("round_trip must lie in (0, 1]")

    n_days = len(p) // periods_per_day
    if n_days == 0:
        raise ValueError(f"need at least {periods_per_day} periods for one day")
    days = p[: n_days * periods_per_day].reshape(n_days, periods_per_day)

    ordered = np.sort(days, axis=1)
    low = ordered[:, :duration_h].mean(axis=1)
    high = ordered[:, -duration_h:].mean(axis=1)
    return float(np.mean(high - low / round_trip))


def equivalent_full_cycles(discharge_mwh: float, spec: BatterySpec) -> float:
    """Throughput expressed as whole charge-discharge cycles.

    The unit every warranty is written in. A 200 MWh battery that discharged
    73,000 MWh over a year did 365 equivalent full cycles, and whether that is
    inside its warranty is a question with a contractual answer.
    """
    if discharge_mwh < 0:
        raise ValueError("discharge must be non-negative")
    return float(discharge_mwh / spec.energy_mwh)


def realized_round_trip(charge_mwh: float, discharge_mwh: float) -> float:
    """Energy out over energy in, as operated.

    On a window that starts and ends at the same state of charge this
    reproduces the nameplate round trip exactly, because the model carries no
    self-discharge - and that is the point of computing it: a *deviation* from
    nameplate is information.

    A realized figure below nameplate means the window closed with more energy
    in the battery than it started with, so some charged energy has not been
    sold yet. Above nameplate means the opposite - the battery was drained
    into the window's revenue. Either way the comparison is distorted, and the
    fix is a terminal state-of-charge constraint rather than an adjustment to
    the number.
    """
    if charge_mwh <= 0:
        raise ValueError("charged energy must be positive")
    return float(discharge_mwh / charge_mwh)


def annualize(value: float, n_periods: int, hours_per_period: float = 1.0) -> float:
    """Scale a figure measured over ``n_periods`` to a full year.

    Linear extrapolation, which for storage revenue is **wrong** and
    deliberately explicit about being so: revenue is violently seasonal, and
    annualizing a summer month overstates the year by a factor that is
    routinely two or three. Use it for a full year of data, or to state an
    assumption you are making on purpose.
    """
    if n_periods <= 0 or hours_per_period <= 0:
        raise ValueError("n_periods and hours_per_period must be positive")
    return float(value * HOURS_PER_YEAR / (n_periods * hours_per_period))


@dataclass(frozen=True)
class RevenueStack:
    """Where the money came from, normalized for comparison.

    Merchant storage revenue is quoted per megawatt-year because that is the
    unit a capital cost is quoted in: a $280/kW-year revenue stack against a
    $1,400/kW installed cost is a five-year simple payback, and that sentence
    is the entire investment case.
    """

    energy_revenue: float
    as_revenue: float
    degradation_cost: float
    spec: BatterySpec
    n_periods: int
    hours_per_period: float = 1.0

    @property
    def gross_revenue(self) -> float:
        return self.energy_revenue + self.as_revenue

    @property
    def net_revenue(self) -> float:
        return self.gross_revenue - self.degradation_cost

    @property
    def as_share(self) -> float:
        """Fraction of gross revenue from ancillary services.

        Worth watching over time rather than at a point. ERCOT's ancillary
        markets saturated as storage capacity grew - a stack that was 70%
        ancillary in 2021 was under 30% by 2023 - so a pro forma built on a
        historical ancillary share is a bet that the saturation stops.
        """
        return self.as_revenue / self.gross_revenue if self.gross_revenue > 0 else 0.0

    @property
    def revenue_per_mw_year(self) -> float:
        return annualize(self.net_revenue, self.n_periods, self.hours_per_period) / (
            self.spec.power_mw
        )

    @property
    def revenue_per_mwh_year(self) -> float:
        return annualize(self.net_revenue, self.n_periods, self.hours_per_period) / (
            self.spec.energy_mwh
        )

    def summary(self) -> str:
        return (
            f"net {self.net_revenue:,.0f} USD over {self.n_periods} periods "
            f"({self.revenue_per_mw_year:,.0f} USD/MW-year, "
            f"{self.revenue_per_mwh_year:,.0f} USD/MWh-year); "
            f"energy {self.energy_revenue:,.0f}, ancillary {self.as_revenue:,.0f} "
            f"({100 * self.as_share:.0f}%), degradation {self.degradation_cost:,.0f}"
        )
