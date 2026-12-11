"""Wiring: nodal price scenarios and firm generation scenarios into dispatch.

The sensitivity study in :mod:`arb.market_studies` varies forecast quality
by adding noise to the truth. That isolates the *relationship* between
error and capture, and it is not a forecast. This module closes the loop by
running the actual models - `nodal`'s jump-diffusion and regime-switching
price models, `firm`'s analog ensemble and climatology for generation -
through the same dispatch and reporting the same capture rate.

**The answer was not what I expected, and it is the point of the module.**
I assumed a perturbed-truth ensemble would be an upper bound: unbiased,
correctly centered, with none of the structure a real model has to learn.
On CAISO NP15 over the first half of 2025 the real models beat it by about
forty capture points at the same CRPS - jump diffusion scores 11.27 and
captures 66.1%, where perturbed truth at that CRPS captures roughly 26%.

The reason is that i.i.d. noise destroys the *ordering* of hours, and
ordering is the only thing a dispatch optimizer consumes. A forecast that
is wrong about the level all day but right about which hours are cheap
schedules correctly; a forecast that is unbiased hour by hour but has had
the peaks shuffled does not. CRPS averages over exactly that distinction.

It shows up inside the real models too: regime switching has the better
CRPS, 10.11 against 11.27, and captures slightly less, 65.3% against 66.1%.
So the headline sensitivity number - capture points per percent of CRPS
removed - describes a family of forecasts that differ only in noise, and
should not be read as the value of improving a real model by the same
margin. Two forecasts with identical CRPS can be forty points apart in
dispatch, and which one you have depends on the structure of the error
rather than its size.

**The generation half found less than the price half, and saying so is
the result.** Running `firm`'s temporal reconciliation through this same
dispatch asks whether coherence - a daily energy total and the within-day
shape that spends it agreeing with each other - is worth money at a
co-located battery. Across twelve project configurations on 151 days of
CAISO NP15 wind it gained a mean of -1.9 capture points, six of twelve
positive, from -12.6 to +3.4, and the sign of that mean flipped when an
unrelated modeling choice changed. That is a null result. The first
configuration I ran showed +3.1 points and would have looked publishable;
the sweep is the only reason it is not published.

What the same sweep did find is large and one-directional: CAISO's own
day-ahead forecast, driven by numerical weather prediction, beats a rolling
climatology by 21.6 capture points, twelve of twelve configurations, +13.1
to +28.8. So the exchange rate between forecast skill and dispatch dollars
is real and worth about a fifth of the battery's upside here - it is just
not bought by reconciliation.

**The adapter's one job is to not leak.** A forecaster is fitted on data
strictly before the hour it forecasts, refitted on an expanding window, and
asked only for the horizon ahead. Getting that wrong produces a capture
rate near the bound and a result that means nothing, and it is invisible in
the output - which is why the no-leakage property is asserted in the tests
rather than described here.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np

from arb.battery import BatterySpec
from arb.dispatch import perfect_foresight
from arb.markets.base import PriceSeries
from arb.policies import StochasticRolling


def _scenarios(obj) -> np.ndarray:
    """Pull a plain array out of whatever the model returned."""
    values = getattr(obj, "values", obj)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def nodal_forecaster(
    model_factory,
    prices: np.ndarray,
    index: np.ndarray,
    *,
    n_scenarios: int = 40,
    warmup: int = 24 * 30,
    refit_every: int = 168,
):
    """Adapt a ``nodal`` price model to the scenario forecaster arb expects.

    Parameters
    ----------
    model_factory:
        Called with no arguments to produce a fresh, unfitted model. A
        factory rather than an instance, because the model is refitted on
        an expanding window and a stale fit is the leak this guards.
    warmup:
        Hours of history required before the model is trusted. Below it the
        forecaster falls back to persistence, which is what an operator
        with no history would actually do.
    refit_every:
        Refitting every hour over a year is thousands of fits for a
        parameter set that moves slowly. Weekly is the default; the window
        still only ever ends before the forecast start.
    """
    prices = np.asarray(prices, dtype=float)
    index = np.asarray(index)
    cache: dict[int, object] = {}

    def forecaster(start: int, horizon: int) -> np.ndarray:
        stop = min(start + horizon, prices.size)
        if start < warmup:
            # Persistence: repeat the last observed day.
            tail = prices[max(start - 24, 0) : start]
            if tail.size == 0:
                tail = prices[:1]
            base = np.resize(tail, horizon)
            return np.repeat(base[None, :], n_scenarios, axis=0)

        anchor = (start // refit_every) * refit_every
        model = cache.get(anchor)
        if model is None:
            model = model_factory()
            # Strictly before the anchor, and the anchor is at or before
            # start, so nothing at or after `start` can reach the fit.
            y_fit, idx_fit = prices[:anchor], index[:anchor]
            takes_index = len(inspect.signature(model.fit).parameters) > 1
            model.fit(y_fit, idx_fit) if takes_index else model.fit(y_fit)
            cache.clear()
            cache[anchor] = model

        want = index[start:stop]
        try:
            out = model.predict(len(want), want, n_scenarios=n_scenarios)
        except TypeError:
            out = model.predict(len(want), want)
        scen = _scenarios(out)
        if scen.shape[1] < horizon:  # the series ran out
            pad = np.repeat(scen[:, -1:], horizon - scen.shape[1], axis=1)
            scen = np.concatenate([scen, pad], axis=1)
        if scen.shape[0] < n_scenarios:
            scen = np.repeat(scen, int(np.ceil(n_scenarios / scen.shape[0])), axis=0)
        return scen[:n_scenarios, :horizon]

    return forecaster


@dataclass(frozen=True)
class ModelValue:
    """What one forecasting model was worth, in dispatch."""

    name: str
    crps: float
    revenue: float
    capture: float
    bound: float
    n_scenarios: int

    def __str__(self) -> str:
        return f"{self.name:<26}{self.crps:>8.2f}{self.revenue:>12,.0f}{100 * self.capture:>9.1f}%"


def value_of_price_models(
    series: PriceSeries,
    spec: BatterySpec,
    models: dict,
    *,
    cycle_cost: float = 0.0,
    n_scenarios: int = 24,
    lookahead_h: int = 24,
    commit_h: int = 1,
    warmup: int = 24 * 30,
    refit_every: int = 168,
) -> list[ModelValue]:
    """Run each ``nodal`` model through dispatch and score both ends.

    CRPS is measured on the *same* scenarios the dispatch consumed, at the
    same hours, rather than on a separate scoring pass. Scoring a different
    draw is how a forecast gets credited with accuracy the optimizer never
    saw.
    """
    from filt import crps_ensemble

    prices, index = series.values, series.timestamps
    out: list[ModelValue] = []

    for name, factory in models.items():
        fc = nodal_forecaster(
            factory, prices, index, n_scenarios=n_scenarios, warmup=warmup, refit_every=refit_every
        )
        seen: list[tuple[int, np.ndarray]] = []

        def recording(start: int, horizon: int, _fc=fc, _seen=seen) -> np.ndarray:
            scen = _fc(start, horizon)
            _seen.append((start, scen))
            return scen

        run = StochasticRolling(
            scenario_forecaster=recording,
            lookahead_h=lookahead_h,
            commit_h=commit_h,
            cycle_cost=cycle_cost,
        ).run(prices, spec)

        # Score only the hours the policy actually committed on, which is
        # the first commit_h of each window.
        scores = []
        for start, scen in seen:
            stop = min(start + commit_h, prices.size)
            if stop <= start:
                continue
            scores.append(float(crps_ensemble(prices[start:stop], scen[:, : stop - start])))
        crps = float(np.mean(scores)) if scores else float("nan")

        terminal = float(run.soc_mwh[-1] / spec.energy_mwh)
        bound = float(
            perfect_foresight(
                prices, spec, soc0=0.5, terminal_soc=terminal, cycle_cost=cycle_cost
            ).revenue
        )
        out.append(
            ModelValue(
                name=name,
                crps=crps,
                revenue=float(run.revenue),
                capture=float(run.revenue) / bound if bound else 0.0,
                bound=bound,
                n_scenarios=n_scenarios,
            )
        )
    return out


def firm_generation_scenarios(
    model,
    predictors: np.ndarray,
    hours: np.ndarray,
    *,
    index: np.ndarray | None = None,
    n_scenarios: int = 24,
) -> np.ndarray:
    """A ``firm`` generation ensemble, as a plain ``(n_scenarios, periods)`` array.

    Kept separate from the price adapter because the two differ in a way
    that matters: a generation forecast is bounded below by zero and above
    by nameplate, and an ensemble that violates either is not merely
    inaccurate, it is physically impossible and will be dispatched against.
    """
    try:
        out = model.predict(predictors, hours, index=index)
    except TypeError:
        out = model.predict(hours, index, n_scenarios=n_scenarios)
    scen = _scenarios(out)
    if np.any(scen < 0):
        scen = np.clip(scen, 0.0, None)
    return scen[:n_scenarios]


# ----------------------------------------------------------------------
# The firm half: what a coherent generation forecast is worth in dispatch
# ----------------------------------------------------------------------
#
# The price study above asks what a better price forecast is worth. This
# one asks the same question of a generation forecast, and it is a
# different question in one respect that turns out to dominate the answer.
#
# A price forecast is consumed only as an ordering. A generation forecast
# is consumed as a *quantity*: the plan says charge nine megawatts from the
# plant's own output, and if seven show up the other two cannot be charged
# from somewhere else. The schedule is not merely suboptimal, it is
# infeasible, and something has to give. What gives is modeled explicitly
# in :func:`settle_against_truth` rather than assumed away, because the
# cost of a generation forecast error lives entirely in that repair.


@dataclass(frozen=True)
class ColocatedValue:
    """One generation forecast, run through dispatch and settled."""

    label: str
    crps: float
    mae: float
    revenue: float
    generation_only_revenue: float
    bound_revenue: float
    bound_generation_only: float
    curtailed_mwh: float
    short_hours: int
    """Hours where realized output fell below the plan's charge instruction."""

    @property
    def uplift(self) -> float:
        return self.revenue - self.generation_only_revenue

    @property
    def bound_uplift(self) -> float:
        return self.bound_revenue - self.bound_generation_only

    @property
    def uplift_capture(self) -> float:
        """The number that actually measures the forecast.

        Total-revenue capture is near 100% for any forecast at all, because
        selling the plant's output at the market price is most of the money
        and happens whether the battery is scheduled well or badly. The
        battery's contribution is the uplift, and the uplift is where a
        forecast error shows up.
        """
        denom = self.bound_uplift
        return float("nan") if denom == 0 else self.uplift / denom

    @property
    def revenue_capture(self) -> float:
        return self.revenue / self.bound_revenue if self.bound_revenue else float("nan")


def settle_against_truth(
    plan,
    realized_gen: np.ndarray,
    prices: np.ndarray,
    spec: BatterySpec,
    poi_mw: float,
    soc0: float,
    *,
    allow_import: bool = True,
) -> tuple[float, float, float, int, float]:
    """Meet a committed schedule with the generation that actually arrived.

    Returns ``(revenue, generation_only_revenue, curtailed_mwh,
    short_hours, soc_end)``.

    The repair rules, and why each is the conservative choice:

    ``charge_from_gen`` is capped at realized output. A plan to store
    energy the plant did not produce simply does not store it; buying the
    shortfall from the grid instead would hand the forecast a free hedge
    that no tax-credit-constrained project has.

    ``discharge`` is capped at the energy actually in the battery. This is
    the error that propagates: an hour that under-charged leaves every
    later hour of the commitment short, so a single morning miss can cost
    the whole evening peak. Nothing here re-optimizes to recover it, which
    is deliberate - the point is to price the forecast, not to price a
    smarter intraday desk.

    Generation above forecast is exported if the interconnection has room
    and curtailed if it does not. That asymmetry is real and is the reason
    an over-built project wants a *calibrated* forecast rather than a
    conservative one.
    """
    g = np.asarray(realized_gen, dtype=float)
    p = np.asarray(prices, dtype=float)
    n = len(g)
    E = spec.energy_mwh
    e_lo, e_hi = spec.soc_min * E, spec.soc_max * E
    soc = soc0 * E

    revenue = 0.0
    curtailed = 0.0
    short = 0
    for t in range(n):
        want_cg = float(plan.charge_from_gen_mw[t])
        cg = min(want_cg, g[t])
        if cg < want_cg - 1e-9:
            short += 1
        cn = float(plan.charge_from_grid_mw[t])
        # Charge is bounded by power and by remaining headroom. The plan was
        # feasible against its own forecast and charge never exceeds it, so
        # this binds only through drift in state of charge.
        room = max(0.0, (e_hi - soc) / spec.eta_charge)
        total_c = min(cg + cn, spec.power_mw, room)
        if total_c < cg + cn - 1e-9:
            cg = min(cg, total_c)
            cn = max(0.0, total_c - cg)
        d = min(
            float(plan.discharge_mw[t]),
            spec.power_mw,
            max(0.0, (soc - e_lo) * spec.eta_discharge),
        )
        export = g[t] - cg - cn + d
        if export > poi_mw:
            curtailed += export - poi_mw
            export = poi_mw
        import_cap = poi_mw if allow_import else 0.0
        export = max(export, -import_cap)
        revenue += p[t] * export
        soc += spec.eta_charge * (cg + cn) - d / spec.eta_discharge
        soc = min(max(soc, e_lo), e_hi)

    gen_only = float(np.sum(p * np.minimum(g, poi_mw)))
    return revenue, gen_only, curtailed, short, soc / E


def colocated_forecast_value(
    label: str,
    prices: np.ndarray,
    realized_gen: np.ndarray,
    forecast,
    spec: BatterySpec,
    poi_mw: float,
    *,
    horizon: int = 24,
    step: int = 24,
    soc0: float = 0.5,
    cycle_cost: float = 0.0,
    grid_charge_fraction: float = 0.25,
    crps: float = float("nan"),
) -> tuple[ColocatedValue, np.ndarray]:
    """Roll a generation forecast through co-located dispatch and settle it.

    ``forecast(start, horizon)`` returns generation scenarios shaped
    ``(n_draws, horizon)``. The planning path is the scenario mean, because
    :func:`arb.colocated.colocated_dispatch` is a deterministic program;
    the ensemble is used for scoring and for the mean, not for a stochastic
    program. Say so rather than implying otherwise - a stochastic
    co-located formulation is a different piece of work and is not here.

    The denominator is the same rolling policy given perfect knowledge of
    generation, not the full-horizon optimum. That isolates forecast error
    from horizon truncation: a 24-hour window cannot see a spread that
    opens on the third day, and charging a forecast for that would be
    measuring the window.
    """
    from arb.colocated import colocated_dispatch

    p = np.asarray(prices, dtype=float)
    g = np.asarray(realized_gen, dtype=float)
    n = len(p)
    soc = soc0
    revenue = gen_only = curtailed = 0.0
    short = 0
    planned_mean = np.full(n, np.nan)

    for start in range(0, n, step):
        stop = min(start + horizon, n)
        scen = _scenarios(forecast(start, stop - start))
        plan_gen = np.clip(np.nanmean(scen, axis=0), 0.0, None)
        planned_mean[start : start + min(step, stop - start)] = plan_gen[: min(step, stop - start)]
        plan = colocated_dispatch(
            p[start:stop],
            plan_gen,
            spec,
            poi_mw,
            soc0=soc,
            cycle_cost=cycle_cost,
            grid_charge_fraction=grid_charge_fraction,
        )
        commit = min(step, stop - start)
        sl = slice(start, start + commit)

        class _Head:
            charge_from_gen_mw = plan.charge_from_gen_mw[:commit]
            charge_from_grid_mw = plan.charge_from_grid_mw[:commit]
            discharge_mw = plan.discharge_mw[:commit]

        rev, go, cur, sh, soc = settle_against_truth(_Head, g[sl], p[sl], spec, poi_mw, soc)
        revenue += rev
        gen_only += go
        curtailed += cur
        short += sh

    bound = _perfect_rolling(
        p, g, spec, poi_mw, horizon, step, soc0, cycle_cost, grid_charge_fraction
    )
    mae = float(np.nanmean(np.abs(planned_mean - g)))
    return (
        ColocatedValue(
            label=label,
            crps=crps,
            mae=mae,
            revenue=revenue,
            generation_only_revenue=gen_only,
            bound_revenue=bound[0],
            bound_generation_only=bound[1],
            curtailed_mwh=curtailed,
            short_hours=short,
        ),
        planned_mean,
    )


def _perfect_rolling(p, g, spec, poi_mw, horizon, step, soc0, cycle_cost, grid_charge_fraction):
    """The same rolling policy, told the truth. The denominator."""
    from arb.colocated import colocated_dispatch

    n = len(p)
    soc = soc0
    revenue = gen_only = 0.0
    for start in range(0, n, step):
        stop = min(start + horizon, n)
        plan = colocated_dispatch(
            p[start:stop],
            g[start:stop],
            spec,
            poi_mw,
            soc0=soc,
            cycle_cost=cycle_cost,
            grid_charge_fraction=grid_charge_fraction,
        )
        commit = min(step, stop - start)
        revenue += float(np.sum(p[start : start + commit] * plan.export_mw[:commit]))
        gen_only += float(
            np.sum(p[start : start + commit] * np.minimum(g[start : start + commit], poi_mw))
        )
        soc = float(plan.soc_mwh[commit - 1] / spec.energy_mwh)
    return revenue, gen_only


def temporal_hierarchy(hours_per_block: int = 4):
    """A within-day temporal hierarchy: hours, blocks, day.

    Requires ``firm``. The structure is the one a dispatch problem actually
    cares about - the day's energy total and the shape that spends it have
    to be the same forecast - and it is the structure an independently
    fitted set of forecasts will violate, because the model that suits a
    smooth daily total is not the model that suits a noisy single hour.
    """
    from firm.hierarchy import Hierarchy

    if 24 % hours_per_block:
        raise ValueError(f"hours_per_block must divide 24, got {hours_per_block}")
    leaves = [f"h{h:02d}" for h in range(24)]
    n_blocks = 24 // hours_per_block
    blocks = {
        f"b{i}": leaves[i * hours_per_block : (i + 1) * hours_per_block] for i in range(n_blocks)
    }
    return Hierarchy(leaves=leaves, parents={"day": list(blocks), **blocks})


def reconcile_rolling(
    hierarchy,
    ensembles: np.ndarray,
    observations: np.ndarray,
    *,
    method: str = "mint_shrink",
    min_residuals: int = 30,
) -> np.ndarray:
    """Reconcile day by day, with the covariance fitted only on the past.

    ``ensembles`` is ``(n_days, n_draws, n_series)`` and ``observations``
    is ``(n_days, n_series)``, both in ``hierarchy.names`` order.

    MinT needs a residual covariance, and where that covariance comes from
    is the whole correctness question. Fitting it once on the full sample
    lets the projection know how January's errors covary with June's, which
    inflates the apparent benefit of reconciliation - measurably: on CAISO
    NP15 wind it improved the reconciled forecast's CRPS by four points and
    changed its dispatch value by half of one. Before ``min_residuals`` days
    have accumulated there is no covariance to estimate and the projection
    falls back to ordinary least squares, which needs none.
    """
    from firm.probabilistic import reconcile_ensembles

    resid = np.stack([ensembles[i].mean(0) - observations[i] for i in range(len(ensembles))])
    out = np.empty_like(ensembles)
    for i in range(len(ensembles)):
        past = resid[:i]
        if len(past) < min_residuals:
            out[i] = reconcile_ensembles(hierarchy, ensembles[i][:, None, :], method="ols")[:, 0, :]
        else:
            out[i] = reconcile_ensembles(
                hierarchy, ensembles[i][:, None, :], method=method, residuals=past
            )[:, 0, :]
    return out
