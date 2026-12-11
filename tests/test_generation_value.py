"""The generation half of the suite: settlement, and the sweep that killed a finding."""

from __future__ import annotations

import numpy as np
import pytest

from arb.battery import BatterySpec
from arb.suite import (
    ColocatedValue,
    colocated_forecast_value,
    reconcile_rolling,
    settle_against_truth,
    temporal_hierarchy,
)

SPEC = BatterySpec(power_mw=10.0, energy_mwh=40.0)


class Plan:
    def __init__(self, cg, cn, d):
        self.charge_from_gen_mw = np.asarray(cg, dtype=float)
        self.charge_from_grid_mw = np.asarray(cn, dtype=float)
        self.discharge_mw = np.asarray(d, dtype=float)


def test_charge_from_generation_is_capped_at_what_arrived():
    """A plan to store energy the plant did not produce stores nothing."""
    plan = Plan(cg=[8.0], cn=[0.0], d=[0.0])
    rev, _, _, short, soc_end = settle_against_truth(
        plan, realized_gen=[3.0], prices=[50.0], spec=SPEC, poi_mw=20.0, soc0=0.5
    )
    assert short == 1
    # Three megawatts arrived and all three were stored, so nothing exported.
    assert rev == pytest.approx(0.0)
    assert soc_end == pytest.approx(0.5 + SPEC.eta_charge * 3.0 / 40.0)


def test_the_shortfall_is_not_bought_from_the_grid():
    """Grid charging stays at the planned level; it is not a free hedge."""
    plan = Plan(cg=[6.0], cn=[2.0], d=[0.0])
    rev, _, _, _, soc_end = settle_against_truth(
        plan, realized_gen=[1.0], prices=[40.0], spec=SPEC, poi_mw=20.0, soc0=0.5
    )
    stored = 1.0 + 2.0
    assert soc_end == pytest.approx(0.5 + SPEC.eta_charge * stored / 40.0)
    # One megawatt generated, one stored, two imported: export is -2.
    assert rev == pytest.approx(40.0 * -2.0)


def test_an_undercharged_hour_disarms_a_later_discharge():
    """The error that propagates, and the reason a morning miss costs an evening."""
    plan = Plan(cg=[10.0, 0.0], cn=[0.0, 0.0], d=[0.0, 10.0])
    empty = BatterySpec(power_mw=10.0, energy_mwh=40.0, soc_min=0.0, soc_max=1.0)
    rev, _, _, _, _ = settle_against_truth(
        plan, realized_gen=[0.0, 0.0], prices=[1.0, 100.0], spec=empty, poi_mw=20.0, soc0=0.0
    )
    # Nothing was charged, so nothing can be discharged into the $100 hour.
    assert rev == pytest.approx(0.0)


def test_generation_above_forecast_is_exported_until_the_poi_fills():
    plan = Plan(cg=[0.0, 0.0], cn=[0.0, 0.0], d=[0.0, 0.0])
    rev, gen_only, curtailed, _, _ = settle_against_truth(
        plan, realized_gen=[5.0, 30.0], prices=[10.0, 10.0], spec=SPEC, poi_mw=20.0, soc0=0.5
    )
    assert curtailed == pytest.approx(10.0)
    assert rev == pytest.approx(10.0 * (5.0 + 20.0))
    assert gen_only == pytest.approx(rev)


def test_uplift_capture_discriminates_where_revenue_capture_does_not():
    """Why the reported metric is the uplift and not the revenue.

    Selling the plant's output is most of the money and happens whether the
    battery is scheduled well or badly, so revenue capture is near one for
    anything. The spread lives in the uplift.
    """
    good = ColocatedValue(
        label="good",
        crps=1.0,
        mae=1.0,
        revenue=1_030_000.0,
        generation_only_revenue=1_000_000.0,
        bound_revenue=1_040_000.0,
        bound_generation_only=1_000_000.0,
        curtailed_mwh=0.0,
        short_hours=0,
    )
    bad = ColocatedValue(
        label="bad",
        crps=2.0,
        mae=2.0,
        revenue=1_010_000.0,
        generation_only_revenue=1_000_000.0,
        bound_revenue=1_040_000.0,
        bound_generation_only=1_000_000.0,
        curtailed_mwh=0.0,
        short_hours=0,
    )
    assert good.revenue_capture - bad.revenue_capture < 0.02
    assert good.uplift_capture - bad.uplift_capture > 0.4


def test_perfect_generation_knowledge_captures_the_bound_exactly():
    """The denominator is the same policy told the truth, so it scores one.

    This is what makes the capture rate a measure of the forecast rather
    than of the planning horizon.
    """
    rng = np.random.default_rng(3)
    n = 96
    gen = np.clip(40 + 30 * np.sin(np.arange(n) / 3.3) + rng.normal(0, 5, n), 0, None)
    price = 30 + 25 * np.sin(2 * np.pi * (np.arange(n) % 24) / 24 - 1.3)

    def truth(start, horizon):
        return gen[start : start + horizon][None, :]

    val, _ = colocated_forecast_value("perfect", price, gen, truth, SPEC, 80.0, horizon=24, step=24)
    assert val.uplift_capture == pytest.approx(1.0, abs=1e-6)
    assert val.short_hours == 0


def test_a_worse_generation_forecast_captures_less():
    rng = np.random.default_rng(11)
    n = 24 * 20
    gen = np.clip(40 + 30 * np.sin(np.arange(n) / 3.3) + rng.normal(0, 6, n), 0, None)
    price = 30 + 25 * np.sin(2 * np.pi * (np.arange(n) % 24) / 24 - 1.3)

    def noisy(sigma, seed):
        r = np.random.default_rng(seed)

        def f(start, horizon):
            window = gen[start : start + horizon]
            return np.clip(window[None, :] + r.normal(0, sigma, (20, horizon)), 0, None)

        return f

    tight, _ = colocated_forecast_value("tight", price, gen, noisy(2.0, 1), SPEC, 80.0)
    loose, _ = colocated_forecast_value("loose", price, gen, noisy(25.0, 1), SPEC, 80.0)
    assert tight.uplift_capture > loose.uplift_capture


def test_the_temporal_hierarchy_sums_hours_into_blocks_into_a_day():
    hier = temporal_hierarchy()
    assert len(hier.names) == 31
    assert hier.names[0] == "day"
    S = hier.summing_matrix()
    bottom = np.arange(1.0, 25.0)
    rolled = S @ bottom
    assert rolled[0] == pytest.approx(bottom.sum())
    # Six blocks of four consecutive hours.
    assert rolled[1] == pytest.approx(bottom[:4].sum())
    assert rolled[6] == pytest.approx(bottom[20:].sum())


def test_reconciliation_makes_every_draw_coherent():
    pytest.importorskip("firm")
    rng = np.random.default_rng(5)
    hier = temporal_hierarchy()
    S = hier.summing_matrix()
    n_agg = len(hier.names) - 24
    n_days, draws = 50, 12
    obs = np.stack([(S @ rng.uniform(0, 60, 24)) for _ in range(n_days)])
    # Deliberately incoherent: every series perturbed on its own.
    ens = obs[:, None, :] + rng.normal(0, 8, (n_days, draws, len(hier.names)))
    before = np.abs((S[:n_agg] @ ens[..., n_agg:, None])[..., 0] - ens[..., :n_agg]).mean()
    rec = reconcile_rolling(hier, ens, obs, min_residuals=20)
    after = np.abs((S[:n_agg] @ rec[..., n_agg:, None])[..., 0] - rec[..., :n_agg]).mean()
    assert before > 1.0
    assert after < 1e-8


def test_the_mint_covariance_never_sees_the_day_it_reconciles():
    """The leak this module exists to avoid, asserted rather than described.

    Reconciling day ``k`` must give the same answer whether or not the days
    after it exist in the array at all.
    """
    pytest.importorskip("firm")
    rng = np.random.default_rng(9)
    hier = temporal_hierarchy()
    S = hier.summing_matrix()
    n_days, draws = 60, 8
    obs = np.stack([(S @ rng.uniform(0, 60, 24)) for _ in range(n_days)])
    ens = obs[:, None, :] + rng.normal(0, 7, (n_days, draws, len(hier.names)))

    full = reconcile_rolling(hier, ens, obs, min_residuals=20)
    truncated = reconcile_rolling(hier, ens[:45], obs[:45], min_residuals=20)
    assert np.allclose(full[:45], truncated, atol=1e-9)
