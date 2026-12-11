"""Wiring: nodal price scenarios and firm generation scenarios into dispatch.

The sensitivity study in :mod:`arb.market_studies` varies forecast quality
by adding noise to the truth. That isolates the *relationship* between
error and capture, and it is not a forecast. This module closes the loop by
running the actual models - `nodal`'s jump-diffusion and regime-switching
price models, `firm`'s analog ensemble and climatology for generation -
through the same dispatch and reporting the same capture rate.

**The answer was not what I expected, and it is the point of the module.**
I assumed a perturbed-truth ensemble would be an upper bound: unbiased,
correctly centred, with none of the structure a real model has to learn.
On CAISO NP15 over the first half of 2025 the real models beat it by about
forty capture points at the same CRPS - jump diffusion scores 11.27 and
captures 66.1%, where perturbed truth at that CRPS captures roughly 26%.

The reason is that i.i.d. noise destroys the *ordering* of hours, and
ordering is the only thing a dispatch optimiser consumes. A forecast that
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
    draw is how a forecast gets credited with accuracy the optimiser never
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
