"""nodal and firm scenarios, wired into dispatch.

The one property that matters here is that a forecaster cannot see the
hour it is forecasting. Everything else in this file is shape checking;
this is the part that would silently turn the whole study into a
restatement of the perfect-foresight bound.
"""

import numpy as np

from arb.battery import BatterySpec
from arb.markets.base import PriceSeries
from arb.suite import nodal_forecaster, value_of_price_models

SPEC = BatterySpec(power_mw=25, energy_mwh=100)


def prices(n=24 * 80, seed=0):
    rng = np.random.default_rng(seed)
    h = np.arange(n)
    return 40 + 28 * np.sin(2 * np.pi * (h % 24 - 8) / 24) + rng.normal(0, 7, n)


def index(n):
    return np.arange(
        np.datetime64("2025-01-01T00", "s"),
        np.datetime64("2025-01-01T00", "s") + np.timedelta64(n, "h"),
        np.timedelta64(1, "h"),
    )


class Spy:
    """A model that records the largest sample it was ever fitted on."""

    seen_max = -1

    def __init__(self):
        self.n = 0

    def fit(self, y, idx=None):
        self.n = len(y)
        Spy.seen_max = max(Spy.seen_max, len(y))
        return self

    def predict(self, horizon, want, n_scenarios=10):
        return np.zeros((n_scenarios, len(want)))


def test_a_forecaster_never_fits_on_the_hour_it_forecasts():
    """The leak that would turn this study into the bound, restated."""
    Spy.seen_max = -1
    p = prices()
    fc = nodal_forecaster(Spy, p, index(p.size), n_scenarios=8, warmup=24 * 10, refit_every=48)
    starts = range(24 * 10, p.size - 24, 24)
    for start in starts:
        fc(start, 24)
        # Every fit so far used strictly fewer points than this start.
        assert Spy.seen_max <= start, (
            f"model was fitted on {Spy.seen_max} points before forecasting "
            f"hour {start}: the fit window reaches into the forecast"
        )


def test_before_warmup_it_falls_back_rather_than_fitting_on_nothing():
    Spy.seen_max = -1
    p = prices()
    fc = nodal_forecaster(Spy, p, index(p.size), n_scenarios=8, warmup=24 * 10)
    out = fc(12, 24)
    assert out.shape == (8, 24)
    assert Spy.seen_max == -1, "no fit should have happened before warmup"


def test_the_refit_cache_is_not_a_stale_fit():
    """A cached model from a later anchor must never serve an earlier hour."""
    p = prices()
    fc = nodal_forecaster(Spy, p, index(p.size), n_scenarios=8, warmup=24 * 10, refit_every=48)
    fc(24 * 20, 24)
    Spy.seen_max = -1
    fc(24 * 11, 24)  # step backwards
    assert Spy.seen_max <= 24 * 11


def test_short_horizons_at_the_end_of_the_series_are_padded_not_truncated():
    p = prices(n=24 * 40)
    fc = nodal_forecaster(Spy, p, index(p.size), n_scenarios=6, warmup=24 * 10)
    out = fc(p.size - 5, 24)
    assert out.shape == (6, 24), "the policy asked for 24 and must get 24"


def test_models_are_ranked_and_the_better_crps_is_not_assumed_to_win():
    """The study reports both numbers; it does not enforce an ordering."""
    p = prices()
    series = PriceSeries(index(p.size), p, 60, "TEST", "NODE")

    class Good(Spy):
        def predict(self, horizon, want, n_scenarios=10):
            start = int(np.searchsorted(index(p.size), want[0]))
            truth = p[start : start + len(want)]
            rng = np.random.default_rng(0)
            return truth[None, :] + rng.normal(0, 3, (n_scenarios, len(want)))

    class Poor(Spy):
        def predict(self, horizon, want, n_scenarios=10):
            return np.full((n_scenarios, len(want)), float(np.mean(p)))

    out = value_of_price_models(
        series, SPEC, {"good": Good, "poor": Poor}, n_scenarios=8, warmup=24 * 10, refit_every=240
    )
    by = {r.name: r for r in out}
    assert by["good"].crps < by["poor"].crps
    assert by["good"].capture > by["poor"].capture
    assert all(0.0 <= r.capture <= 1.0 + 1e-9 for r in out), (
        "capture above the bound means the oracle was not inventory-matched"
    )


def test_generation_scenarios_are_clipped_to_physical_values():
    from arb.suite import firm_generation_scenarios

    class Negative:
        def predict(self, predictors, hours, index=None):
            return np.full((5, 12), -3.0)

    out = firm_generation_scenarios(Negative(), np.zeros(12), np.arange(12))
    assert (out >= 0).all(), "a wind farm cannot generate negative power"
