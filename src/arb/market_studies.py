"""Studies that need real prices: monthly capture, and what a forecast buys.

Everything here reports the same number, percent of perfect-foresight
revenue on the same prices under the same physics, so a month, a node, a
policy and a forecast quality are all comparable to each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arb.battery import BatterySpec
from arb.dispatch import perfect_foresight
from arb.markets.base import PriceSeries
from arb.policies import (
    RollingIntrinsic,
    StochasticRolling,
    ensemble_forecaster,
    perfect_forecaster,
)


@dataclass(frozen=True)
class MonthlyCapture:
    months: list[str]
    bound: np.ndarray
    achieved: np.ndarray
    capture: np.ndarray
    spread: np.ndarray
    node: str
    forecast: np.ndarray | None = None
    forecast_capture: np.ndarray | None = None
    sigma: float = 0.0

    def table(self) -> str:
        has_fc = self.forecast is not None
        head = f"{'month':<9}{'bound $':>12}{'perfect':>9}"
        if has_fc:
            head += f"{'forecast $':>12}{'capture':>9}"
        head += f"{'TB4 $/MWh':>11}"
        rows = [head]
        for i, m in enumerate(self.months):
            row = f"{m:<9}{self.bound[i]:>12,.0f}{100 * self.capture[i]:>8.1f}%"
            if has_fc:
                row += f"{self.forecast[i]:>12,.0f}{100 * self.forecast_capture[i]:>8.1f}%"
            row += f"{self.spread[i]:>11.2f}"
            rows.append(row)
        total = (
            f"{'year':<9}{self.bound.sum():>12,.0f}"
            f"{100 * self.achieved.sum() / self.bound.sum():>8.1f}%"
        )
        if has_fc:
            total += (
                f"{self.forecast.sum():>12,.0f}"
                f"{100 * self.forecast.sum() / self.bound.sum():>8.1f}%"
            )
        total += f"{np.mean(self.spread):>11.2f}"
        rows.append(total)
        return "\n".join(rows)


def _months(series: PriceSeries):
    keys = series.timestamps.astype("datetime64[M]")
    for m in np.unique(keys):
        yield str(m), np.flatnonzero(keys == m)


def monthly_capture(
    series: PriceSeries,
    spec: BatterySpec,
    *,
    cycle_cost: float = 0.0,
    lookahead_h: int = 24,
    commit_h: int = 1,
    forecast_sigma: float = 0.0,
    n_scenarios: int = 30,
    seed: int = 0,
) -> MonthlyCapture:
    """Capture rate month by month against a monthly perfect-foresight bound.

    The bound is recomputed per month rather than taken as a slice of an
    annual solve. An annual bound lets the oracle move energy between
    months, which no battery can do and which quietly inflates the
    denominator.
    """
    from arb.metrics import tb_spread

    months, bounds, achieved, spreads, forecast = [], [], [], [], []
    for label, idx in _months(series):
        prices = series.values[idx]
        if prices.size < 48 or not np.isfinite(prices).all():
            continue
        # The policy first, because the oracle has to be matched to the
        # inventory the policy actually ended on. A bound forced back to
        # 50% against a policy that drained the battery is not an upper
        # bound at all, and this study reported capture rates up to 111%
        # before the terminal state was matched.
        policy = RollingIntrinsic(
            forecaster=perfect_forecaster(prices),
            lookahead_h=lookahead_h,
            commit_h=commit_h,
            cycle_cost=cycle_cost,
        )
        run = policy.run(prices, spec)
        terminal = float(run.soc_mwh[-1] / spec.energy_mwh)
        bound = perfect_foresight(
            prices, spec, soc0=0.5, terminal_soc=terminal, cycle_cost=cycle_cost
        )
        months.append(label)
        bounds.append(float(bound.revenue))
        achieved.append(float(run.revenue))
        spreads.append(float(tb_spread(prices, 4)))
        if forecast_sigma > 0:
            # The ensemble goes to the stochastic policy rather than the
            # intrinsic one. Collapsing it to a mean first and calling that
            # a forecast measures the mean, not the distribution, which is
            # the whole quantity this study is about.
            noisy = StochasticRolling(
                scenario_forecaster=ensemble_forecaster(
                    prices, sigma=forecast_sigma, n_scen=n_scenarios, seed=seed
                ),
                lookahead_h=lookahead_h,
                commit_h=commit_h,
                cycle_cost=cycle_cost,
            ).run(prices, spec)
            forecast.append(float(noisy.revenue))
    bounds = np.asarray(bounds)
    achieved = np.asarray(achieved)
    return MonthlyCapture(
        months=months,
        bound=bounds,
        achieved=achieved,
        capture=np.divide(achieved, bounds, out=np.zeros_like(achieved), where=bounds > 0),
        spread=np.asarray(spreads),
        node=series.node,
        forecast=np.asarray(forecast) if forecast else None,
        forecast_capture=(
            np.divide(np.asarray(forecast), bounds, out=np.zeros(len(bounds)), where=bounds > 0)
            if forecast
            else None
        ),
        sigma=forecast_sigma,
    )


@dataclass(frozen=True)
class ForecastSensitivity:
    sigma: np.ndarray
    crps: np.ndarray
    capture: np.ndarray
    revenue: np.ndarray
    bound: float

    def slope_per_percent(self) -> float:
        """Capture-rate points gained per 1% reduction in forecast error.

        Fitted on the middle of the range rather than end to end: the curve
        flattens as the forecast approaches perfect, and a line through the
        endpoints reports a slope that exists nowhere on it.
        """
        ok = np.isfinite(self.crps) & (self.crps > 0)
        x, y = self.crps[ok], self.capture[ok]
        if x.size < 3:
            return float("nan")
        mid = (x >= np.percentile(x, 25)) & (x <= np.percentile(x, 75))
        rel = x[mid] / x.max() * 100.0
        slope = np.polyfit(rel, 100.0 * y[mid], 1)[0]
        return float(-slope)


def forecast_sensitivity(
    prices: np.ndarray,
    spec: BatterySpec,
    *,
    sigmas=(0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 60.0),
    n_scenarios: int = 40,
    cycle_cost: float = 0.0,
    seed: int = 0,
) -> ForecastSensitivity:
    """Capture rate against forecast error, holding everything else fixed.

    The forecaster is an ensemble whose members are the truth plus noise,
    so forecast *skill* is the only thing varying. CRPS is measured on the
    same ensembles that drive the dispatch, which is what makes the x-axis
    a forecast property rather than a tuning knob.
    """
    from filt import crps_ensemble

    bound = float(
        perfect_foresight(prices, spec, soc0=0.5, terminal_soc=0.5, cycle_cost=cycle_cost).revenue
    )
    crps, capture, revenue = [], [], []
    for sigma in sigmas:
        rng = np.random.default_rng(seed)
        if sigma <= 0:
            fc = perfect_forecaster(prices)
            score = 0.0
        else:
            fc = ensemble_forecaster(prices, sigma=sigma, n_scen=n_scenarios, seed=seed)
            members = prices[None, :] + rng.normal(0, sigma, (n_scenarios, prices.size))
            score = float(crps_ensemble(prices, members))
        if sigma <= 0:
            run = RollingIntrinsic(
                forecaster=fc, lookahead_h=24, commit_h=1, cycle_cost=cycle_cost
            ).run(prices, spec)
        else:
            run = StochasticRolling(
                scenario_forecaster=fc, lookahead_h=24, commit_h=1, cycle_cost=cycle_cost
            ).run(prices, spec)
        crps.append(score)
        revenue.append(float(run.revenue))
        capture.append(float(run.revenue) / bound if bound else 0.0)
    return ForecastSensitivity(
        sigma=np.asarray(sigmas, dtype=float),
        crps=np.asarray(crps),
        capture=np.asarray(capture),
        revenue=np.asarray(revenue),
        bound=bound,
    )
