"""Regenerate every figure in the documentation.

    python docs/figures/make_figures.py

Each figure is written twice, once for a light background and once for a dark
one, because GitHub renders markdown in whichever theme the reader chose and a
single SVG cannot satisfy both. The markdown embeds them behind a ``<picture>``
element so the browser picks.

Every number plotted here is computed by calling the library, not transcribed,
so a figure cannot drift away from the code it documents.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids. Without a fixed salt, matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run.
matplotlib.rcParams["svg.hashsalt"] = "arb-docs"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from arb import (  # noqa: E402
    AncillaryPrices,
    AncillaryProduct,
    BatterySpec,
    DegradationModel,
    RollingIntrinsic,
    dispatch,
    perfect_foresight,
    run_backtest,
    stochastic_dispatch,
)
from arb.colocated import colocated_dispatch, generation_only_revenue  # noqa: E402
from arb.metrics import tb_spread  # noqa: E402
from arb.policies import ensemble_forecaster, perfect_forecaster  # noqa: E402
from arb.risk import cvar_dispatch, risk_frontier  # noqa: E402

OUT = Path(__file__).parent

THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
    },
}


def styled(mode, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def save(fig, name, mode):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}-{mode}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def legend(ax, t, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for text in leg.get_texts():
        text.set_color(t["ink2"])


def prices_30d(seed=7, days=30):
    r = np.random.default_rng(seed)
    h = np.arange(days * 24)
    p = 35 + 28 * np.sin(2 * np.pi * (h % 24) / 24 - 1.3) + r.normal(0, 6, h.size)
    return p + (r.random(h.size) < 0.004) * r.exponential(900, h.size)


SPEC = BatterySpec(power_mw=25, energy_mwh=100)
BIG = BatterySpec(power_mw=50, energy_mwh=200)

# Degradation charge used in the co-located figures. A ratio constraint with
# free throughput can be relaxed by cycling energy to no purpose; pricing
# throughput is what stops it. Ten dollars per megawatt-hour is a plausible
# LFP charge and is above the threshold for every point in the uplift sweep -
# five is not, which is why the library reports the measured magnitude rather
# than claiming a safe default. See `arb.colocated.colocated_dispatch`.
CYCLE_COST = 10.0


def price_scenarios(n=24, n_scen=40, seed=3, spike_prob=0.2):
    """A day of price scenarios with a fat upper tail.

    The spike is what makes risk aversion mean anything: a symmetric
    distribution has a tail CVaR can protect, but nothing a *schedule* can do
    about it differently from maximizing the mean.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(n)
    shape = 30 + 25 * np.sin(2 * np.pi * (hours - 8) / 24)
    scen = shape[None, :] + rng.normal(0.0, 12.0, (n_scen, n))
    spiked = rng.random(n_scen) < spike_prob
    scen[spiked, 18] += rng.exponential(300.0, spiked.sum())
    return scen


def solar_plant(days=30, seed=11, nameplate=150.0):
    """An over-built solar plant: cheap at midday, expensive at the evening peak."""
    rng = np.random.default_rng(seed)
    n = 24 * days
    hours = np.arange(n) % 24
    elevation = np.clip(np.sin(np.pi * (hours - 6) / 12), 0.0, None) ** 1.2
    clearness = 1.0 / (1.0 + np.exp(-(1.4 + 0.8 * rng.standard_normal(n))))
    generation = nameplate * elevation * np.clip(clearness, 0.0, 1.0)
    prices = (
        32.0
        + 26.0 * np.sin(2 * np.pi * (hours - 8) / 24)
        - 20.0 * elevation
        + rng.normal(0.0, 7.0, n)
    )
    return prices, generation


# ---------------------------------------------------------------------------
# 1. What a dispatch actually looks like
# ---------------------------------------------------------------------------
def fig_schedule(mode):
    prices = prices_30d()[:72]
    res = perfect_foresight(prices, SPEC, soc0=0.5, terminal_soc=0.5, cycle_cost=15.0)

    fig, axes, t = styled(
        mode, figsize=(7.2, 6.0), nrows=3, sharex=True, gridspec_kw={"height_ratios": [1, 1, 1]}
    )
    px, pw, soc = axes
    hours = np.arange(len(prices))

    px.plot(hours, prices, color=t["ink2"], linewidth=1.4)
    px.set_ylabel("price\n(USD/MWh)")
    title(px, "Three days of perfect-foresight dispatch", t)

    pw.bar(hours, res.discharge_mw, color=t["s1"], width=0.9, linewidth=0)
    pw.bar(hours, -res.charge_mw, color=t["s2"], width=0.9, linewidth=0)
    pw.axhline(0, color=t["grid"], linewidth=1.0)
    pw.set_ylabel("power\n(MW)")
    pw.annotate(
        "discharge", xy=(28, SPEC.power_mw * 0.78), color=t["s1"], fontsize=9, fontweight="bold"
    )
    pw.annotate(
        "charge", xy=(28, -SPEC.power_mw * 0.95), color=t["s2"], fontsize=9, fontweight="bold"
    )

    soc.fill_between(hours, 0, res.soc_mwh, color=t["s3"], alpha=0.25, linewidth=0)
    soc.plot(hours, res.soc_mwh, color=t["s3"], linewidth=2.0)
    soc.axhline(SPEC.soc_max * SPEC.energy_mwh, color=t["ink2"], linewidth=1.0, linestyle=":")
    soc.axhline(SPEC.soc_min * SPEC.energy_mwh, color=t["ink2"], linewidth=1.0, linestyle=":")
    soc.annotate(
        "usable band",
        xy=(len(hours) - 2, SPEC.soc_max * SPEC.energy_mwh),
        xytext=(-4, -14),
        textcoords="offset points",
        ha="right",
        color=t["ink2"],
        fontsize=9,
    )
    soc.set_ylabel("state of charge\n(MWh)")
    soc.set_xlabel("hour")
    save(fig, "dispatch-schedule", mode)


# ---------------------------------------------------------------------------
# 2. What a better forecast is worth
# ---------------------------------------------------------------------------
def fig_forecast_value(mode):
    from filt.scoring import crps_ensemble

    from arb import StochasticRolling

    prices = prices_30d()
    sigmas = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0]
    crps, capture = [], []
    for sigma in sigmas:
        fc = ensemble_forecaster(prices, sigma=sigma, n_scen=24, seed=1)
        ens = fc(0, 24 * 7)
        crps.append(crps_ensemble(prices[: 24 * 7], ens))
        bt = run_backtest(
            prices, SPEC, StochasticRolling(fc, lookahead_h=24, commit_h=4, max_scenarios=8)
        )
        capture.append(bt.capture_rate)

    oracle = run_backtest(prices, SPEC, RollingIntrinsic(perfect_forecaster(prices), 36, 1))

    fig, ax, t = styled(mode)
    ax.plot(crps, np.array(capture) * 100, color=t["s1"], linewidth=2.0, marker="o", markersize=6)
    ax.axhline(oracle.capture_rate * 100, color=t["s3"], linewidth=2.0, linestyle="--")
    ax.annotate(
        "perfect foresight",
        xy=(max(crps), oracle.capture_rate * 100),
        xytext=(-6, -16),
        textcoords="offset points",
        ha="right",
        color=t["s3"],
        fontsize=10,
        fontweight="bold",
    )
    for c, cap, s in zip(crps, capture, sigmas, strict=True):
        if s in (2.0, 20.0, 40.0):
            ax.annotate(
                f"σ={s:.0f}",
                xy=(c, cap * 100),
                xytext=(6, -12),
                textcoords="offset points",
                color=t["ink2"],
                fontsize=9,
            )
    ax.set_xlabel("forecast CRPS (USD/MWh, lower is better)")
    ax.set_ylabel("capture rate (%)")
    title(ax, "Forecast skill converts directly into revenue", t)
    save(fig, "forecast-value", mode)


# ---------------------------------------------------------------------------
# 3. Degradation is non-linear in depth
# ---------------------------------------------------------------------------
def fig_degradation(mode):
    degr = DegradationModel(n_ref=5000, exponent=1.9, replacement_cost=12_000_000)
    depths = np.linspace(0.05, 1.0, 60)
    life = np.array([degr.cycles_to_failure(d) for d in depths])
    marginal = np.array([degr.marginal_cost_per_mwh(d, SPEC.energy_mwh) for d in depths])

    fig, axes, t = styled(mode, figsize=(7.2, 3.6), ncols=2)
    left, right = axes

    left.plot(depths * 100, life, color=t["s1"], linewidth=2.0)
    left.set_yscale("log")
    left.set_xlabel("depth of discharge (%)")
    left.set_ylabel("cycles to end of life")
    title(left, "Cycle life", t)
    left.annotate(
        f"{degr.cycles_to_failure(1.0):,.0f} at 100%",
        xy=(100, degr.cycles_to_failure(1.0)),
        xytext=(-8, 14),
        textcoords="offset points",
        ha="right",
        color=t["ink2"],
        fontsize=9,
    )

    right.plot(depths * 100, marginal, color=t["s2"], linewidth=2.0)
    right.set_xlabel("depth of discharge (%)")
    right.set_ylabel("marginal cost (USD/MWh)")
    title(right, "What the optimizer pays", t)
    for d in (0.2, 0.8):
        right.annotate(
            f"${degr.marginal_cost_per_mwh(d, SPEC.energy_mwh):.0f}",
            xy=(d * 100, degr.marginal_cost_per_mwh(d, SPEC.energy_mwh)),
            xytext=(6, 6),
            textcoords="offset points",
            color=t["ink2"],
            fontsize=9,
        )
    save(fig, "degradation", mode)


# ---------------------------------------------------------------------------
# 4. Energy sufficiency caps long-duration reserve
# ---------------------------------------------------------------------------
def fig_energy_sufficiency(mode):
    durations = [0.5, 1.0, 2.0, 4.0]
    batteries = {
        "1-hour (25 MW / 25 MWh)": BatterySpec(25.0, 25.0, soc_min=0.0, soc_max=1.0),
        "2-hour (25 MW / 50 MWh)": BatterySpec(25.0, 50.0, soc_min=0.0, soc_max=1.0),
        "4-hour (25 MW / 100 MWh)": BatterySpec(25.0, 100.0, soc_min=0.0, soc_max=1.0),
    }
    flat = np.full(24, 40.0)

    fig, ax, t = styled(mode, figsize=(7.2, 4.6))
    colors = [t["s1"], t["s2"], t["s3"]]
    width = 0.26
    x = np.arange(len(durations))
    for i, ((label, spec), shade) in enumerate(zip(batteries.items(), colors, strict=True)):
        awards = []
        for d in durations:
            product = (AncillaryProduct("reserve", "up", duration_h=d),)
            res = dispatch(
                flat,
                spec,
                soc0=1.0,
                products=product,
                as_prices=AncillaryPrices({"reserve": np.full(24, 100.0)}),
            )
            awards.append(res.awards["reserve"].max())
        ax.bar(
            x + (i - 1) * width, awards, width=width - 0.02, color=shade, linewidth=0, label=label
        )
        for xi, a in zip(x, awards, strict=True):
            ax.annotate(
                f"{a:.0f}",
                xy=(xi + (i - 1) * width, a),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                color=t["ink2"],
                fontsize=8,
            )

    ax.axhline(25.0, color=t["ink2"], linewidth=1.0, linestyle=":")
    ax.annotate(
        "inverter rating 25 MW",
        xy=(x[-1] + 0.45, 25.0),
        xytext=(0, 7),
        textcoords="offset points",
        ha="right",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_ylim(0, 29)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d:g} h" for d in durations])
    ax.set_xlabel("product deployment duration")
    ax.set_ylabel("maximum award (MW)")
    title(ax, "Headroom is not enough: a short battery cannot back long reserve", t)
    legend(ax, t, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save(fig, "energy-sufficiency", mode)


# ---------------------------------------------------------------------------
# 5. Why adapting to uncertainty is worth money
# ---------------------------------------------------------------------------
def fig_vss(mode):
    rng = np.random.default_rng(7)
    day = prices_30d()[:24]
    rt = day + rng.normal(0, 8, (60, 24))
    rt[:15, 19] += 1500

    stoch = stochastic_dispatch(day, rt, SPEC, soc0=0.5, terminal_soc=0.5)
    mean_plan = perfect_foresight(rt.mean(axis=0), SPEC, soc0=0.5, terminal_soc=0.5)
    ev = stochastic_dispatch(
        day,
        rt,
        SPEC,
        soc0=0.5,
        terminal_soc=0.5,
        fixed_da=(mean_plan.charge_mw, mean_plan.discharge_mw),
    )

    fig, ax, t = styled(mode)
    bins = np.linspace(
        min(ev.scenario_revenue.min(), stoch.scenario_revenue.min()),
        max(ev.scenario_revenue.max(), stoch.scenario_revenue.max()),
        28,
    )
    ax.hist(
        ev.scenario_revenue,
        bins=bins,
        color=t["s2"],
        alpha=0.75,
        linewidth=0,
        label="planned on mean prices",
    )
    ax.hist(
        stoch.scenario_revenue,
        bins=bins,
        color=t["s1"],
        alpha=0.75,
        linewidth=0,
        label="stochastic plan",
    )
    ax.axvline(ev.expected_revenue, color=t["s2"], linewidth=2.0)
    ax.axvline(stoch.expected_revenue, color=t["s1"], linewidth=2.0)
    vss = stoch.expected_revenue - ev.expected_revenue
    ax.set_xlabel("revenue by scenario (USD)")
    ax.set_ylabel("scenarios")
    title(ax, f"Value of the stochastic solution: ${vss:,.0f}", t)
    legend(ax, t, loc="upper left")
    save(fig, "vss", mode)


# ---------------------------------------------------------------------------
# 6. What tail protection costs
# ---------------------------------------------------------------------------
def fig_risk_frontier(mode):
    """The mean-CVaR efficient frontier for a committed day-ahead schedule.

    The committed window is the whole day on purpose. With hourly recourse
    there is nothing to hedge - the operator simply reacts - and the frontier
    is correctly flat. The decision carries risk only to the extent it is
    locked in.
    """
    scen = price_scenarios()
    points = risk_frontier(
        scen,
        BIG,
        commit_h=24,
        alpha=0.9,
        lambdas=(0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.97, 1.0),
    )
    means = np.array([p.expected_revenue for p in points])
    cvars = np.array([p.cvar for p in points])

    fig, ax, t = styled(mode, figsize=(7.4, 4.4))
    ax.plot(cvars, means, color=t["s1"], linewidth=2.2, marker="o", markersize=5, zorder=3)
    ax.scatter(cvars[0], means[0], s=110, color=t["s2"], zorder=4, linewidth=0)
    ax.annotate(
        "risk-neutral",
        xy=(cvars[0], means[0]),
        xytext=(12, -14),
        textcoords="offset points",
        color=t["s2"],
        fontsize=9,
        fontweight="bold",
    )
    ax.scatter(cvars[-1], means[-1], s=110, color=t["s3"], zorder=4, linewidth=0)
    ax.annotate(
        "maximum CVaR",
        xy=(cvars[-1], means[-1]),
        xytext=(-10, 8),
        textcoords="offset points",
        ha="right",
        color=t["s3"],
        fontsize=9,
        fontweight="bold",
    )

    # The knee, computed rather than eyeballed: the tangency of the frontier
    # with a 45-degree line, which is the schedule chosen by a decision-maker
    # exactly indifferent between a dollar of mean and a dollar of tail.
    # Maximizing (mean + CVaR) is what that indifference means.
    knee = int(np.argmax(means + cvars))
    ax.annotate(
        f"lambda = {points[knee].risk_aversion:.2f}\n"
        f"{cvars[knee] - cvars[0]:,.0f} USD of tail\nfor {means[0] - means[knee]:,.0f} of mean",
        xy=(cvars[knee], means[knee]),
        xytext=(12, -34),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_xlabel("CVaR at 90% - mean revenue in the worst tenth of scenarios (USD)")
    ax.set_ylabel("expected revenue (USD)")
    title(ax, "Up and to the right is better; the curve says what the trade costs", t)
    save(fig, "risk-frontier", mode)


# ---------------------------------------------------------------------------
# 7. The distribution the frontier is moving
# ---------------------------------------------------------------------------
def fig_revenue_distribution(mode):
    scen = price_scenarios()
    neutral = cvar_dispatch(scen, BIG, commit_h=24, risk_aversion=0.0, alpha=0.9)
    averse = cvar_dispatch(scen, BIG, commit_h=24, risk_aversion=0.9, alpha=0.9)

    fig, ax, t = styled(mode, figsize=(7.4, 4.2))
    bins = np.histogram_bin_edges(
        np.concatenate([neutral.scenario_revenue, averse.scenario_revenue]), bins=14
    )
    ax.hist(
        neutral.scenario_revenue,
        bins=bins,
        color=t["s2"],
        alpha=0.55,
        linewidth=0,
        label="risk-neutral",
    )
    ax.hist(
        averse.scenario_revenue,
        bins=bins,
        color=t["s1"],
        alpha=0.55,
        linewidth=0,
        label="risk-averse (lambda = 0.9)",
    )
    for result, shade in ((neutral, t["s2"]), (averse, t["s1"])):
        ax.axvline(result.cvar, color=shade, linewidth=1.8, linestyle="--")
    ax.annotate(
        f"CVaR90 moves {averse.cvar - neutral.cvar:+,.0f} USD",
        xy=(0.5 * (neutral.cvar + averse.cvar), ax.get_ylim()[1] * 0.92),
        ha="center",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_xlabel("revenue by scenario (USD)")
    ax.set_ylabel("scenarios")
    title(
        ax,
        f"The left tail lifts and the mean gives up "
        f"{neutral.expected_revenue - averse.expected_revenue:,.0f} USD",
        t,
    )
    legend(ax, t, loc="upper right")
    save(fig, "revenue-distribution", mode)


# ---------------------------------------------------------------------------
# 8. What a co-located battery is actually for
# ---------------------------------------------------------------------------
def fig_colocated_day(mode):
    prices, generation = solar_plant()
    poi = 100.0
    # A realistic degradation charge, not a cosmetic one: with the
    # grid-charging ratio binding and throughput free, the LP relaxes the
    # ratio by cycling energy pointlessly to grow its denominator, and the
    # library warns about it. See `arb.colocated`.
    result = colocated_dispatch(
        prices, generation, BIG, poi_mw=poi, cycle_cost=CYCLE_COST, terminal_soc=0.5
    )

    # Pick the clearest day: the one with the most clipping.
    spill = np.maximum(generation - poi, 0.0).reshape(-1, 24).sum(axis=1)
    day = int(np.argmax(spill))
    sl = slice(day * 24, (day + 1) * 24)
    h = np.arange(24)

    fig, axes, t = styled(mode, figsize=(7.6, 5.0), nrows=2, sharex=True, height_ratios=[2, 1])
    ax, ax2 = axes
    ax.fill_between(
        h, 0, generation[sl], color=t["s3"], alpha=0.30, linewidth=0, label="generation available"
    )
    ax.plot(h, result.export_mw[sl], color=t["s1"], linewidth=2.0, label="exported at the POI")
    ax.axhline(poi, color=t["s2"], linewidth=1.6, linestyle="--")
    ax.annotate(
        f"interconnection limit, {poi:.0f} MW",
        xy=(0.5, poi),
        xytext=(0, 5),
        textcoords="offset points",
        color=t["s2"],
        fontsize=9,
    )
    clipped = float(np.maximum(generation[sl] - poi, 0.0).sum())
    ax.set_ylabel("MW")
    title(ax, f"Day {day}: {clipped:,.0f} MWh would have been clipped away", t)
    legend(ax, t, loc="upper left", ncol=2)

    ax2.bar(h, result.charge_from_gen_mw[sl], color=t["s3"], linewidth=0, label="charge from plant")
    ax2.bar(
        h,
        result.charge_from_grid_mw[sl],
        bottom=result.charge_from_gen_mw[sl],
        color=t["ink2"],
        linewidth=0,
        label="charge from grid",
    )
    ax2.bar(h, -result.discharge_mw[sl], color=t["s2"], linewidth=0, label="discharge")
    ax2.axhline(0, color=t["grid"], linewidth=1.0)
    ax2.set_xlabel("hour")
    ax2.set_ylabel("MW")
    title(ax2, "The battery charges into the clipping and sells into the evening peak", t)
    legend(ax2, t, loc="lower left", ncol=3)
    save(fig, "colocated-day", mode)


# ---------------------------------------------------------------------------
# 9. Where the uplift comes from, and what the tax credit costs
# ---------------------------------------------------------------------------
def fig_colocated_uplift(mode):
    prices, generation = solar_plant()
    ratios = np.array([0.5, 0.6, 0.7, 0.85, 1.0, 1.3])
    nameplate = float(generation.max())

    free, itc, none, spill = [], [], [], []
    for ratio in ratios:
        poi = ratio * nameplate
        base, spilled = generation_only_revenue(prices, generation, poi)
        spill.append(spilled)
        for cap, store in ((1.0, free), (0.25, itc), (0.0, none)):
            r = colocated_dispatch(
                prices,
                generation,
                BIG,
                poi_mw=poi,
                grid_charge_fraction=cap,
                cycle_cost=CYCLE_COST,
                terminal_soc=0.5,
            )
            store.append(100.0 * (r.revenue / base - 1.0))

    fig, ax, t = styled(mode, figsize=(7.4, 4.4))
    x = np.arange(len(ratios))
    width = 0.26
    for i, (series, shade, label) in enumerate(
        (
            (free, t["s1"], "grid charging unrestricted"),
            (itc, t["s3"], "25% cap (investment tax credit)"),
            (none, t["s2"], "no grid charging"),
        )
    ):
        ax.bar(x + (i - 1) * width, series, width=width, color=shade, linewidth=0, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r:.0%}" for r in ratios], fontsize=9)
    ax.set_xlabel("interconnection limit as a share of plant nameplate")
    ax.set_ylabel("revenue uplift over the plant alone (%)")
    cost = free[0] - none[0]
    title(
        ax,
        f"Tighter interconnection, larger uplift; grid-charging rules cost up to {cost:.0f} points",
        t,
    )
    legend(ax, t, loc="upper right")
    save(fig, "colocated-uplift", mode)


# ---------------------------------------------------------------------------
# 10. What the industry benchmark promises, and what a battery takes
# ---------------------------------------------------------------------------
def fig_tb_spread(mode):
    prices = prices_30d(days=120)
    months = prices.reshape(-1, 24 * 30)

    tb, adjusted, realized = [], [], []
    for block in months:
        tb.append(tb_spread(block, int(SPEC.duration_h)))
        adjusted.append(tb_spread(block, int(SPEC.duration_h), round_trip=SPEC.round_trip))
        oracle = perfect_foresight(block, SPEC, soc0=0.5, terminal_soc=0.5)
        realized.append(oracle.revenue / oracle.discharge_mw.sum())

    fig, ax, t = styled(mode, figsize=(7.4, 4.2))
    x = np.arange(len(months))
    width = 0.26
    for i, (series, shade, label) in enumerate(
        (
            (tb, t["ink2"], f"TB{int(SPEC.duration_h)} benchmark"),
            (adjusted, t["s3"], "efficiency-adjusted"),
            (realized, t["s1"], "achieved by the LP, per MWh discharged"),
        )
    ):
        ax.bar(x + (i - 1) * width, series, width=width, color=shade, linewidth=0, label=label)

    gap = 100.0 * (1.0 - np.mean(realized) / np.mean(tb))
    ax.set_xticks(x)
    ax.set_xticklabels([f"month {i + 1}" for i in x], fontsize=9)
    ax.set_ylabel("USD per MWh discharged")
    title(
        ax,
        f"The benchmark overstates what a {SPEC.duration_h:.0f}-hour battery takes "
        f"by {gap:.0f}% - with perfect foresight",
        t,
    )
    legend(ax, t, loc="upper right")
    save(fig, "tb-spread", mode)


FIGURES = {
    "dispatch-schedule": fig_schedule,
    "forecast-value": fig_forecast_value,
    "degradation": fig_degradation,
    "energy-sufficiency": fig_energy_sufficiency,
    "vss": fig_vss,
    "risk-frontier": fig_risk_frontier,
    "revenue-distribution": fig_revenue_distribution,
    "colocated-day": fig_colocated_day,
    "colocated-uplift": fig_colocated_uplift,
    "tb-spread": fig_tb_spread,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


def caiso_figures():
    """Opt-in: the network-backed figures. Not part of the default run."""
    return _caiso_figures()


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# v0.4: real CAISO results.
#
# These three hit the network. OASIS is cached by arb.markets.base.Cache, so
# the first run of a year is slow and every rerun is free, but a clean
# checkout regenerating figures will spend a few minutes here. They are
# excluded from the CI diff gate for that reason and because a later
# settlement revision can legitimately move a cent.
# ---------------------------------------------------------------------------
def _caiso_figures():
    from datetime import UTC, datetime

    from arb.basis import congestion_risk, nodal_basis
    from arb.battery import BatterySpec
    from arb.market_studies import forecast_sensitivity, monthly_capture
    from arb.markets import caiso

    SPEC = BatterySpec(power_mw=25, energy_mwh=100)
    START, END = datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)

    NP15 = caiso.load_lmp("TH_NP15_GEN-APND", START, END)
    SLAP = caiso.load_lmp("SLAP_PGEB-APND", START, END)
    NPC = caiso.load_lmp_components("TH_NP15_GEN-APND", START, END)
    SLC = caiso.load_lmp_components("SLAP_PGEB-APND", START, END)
    MC = monthly_capture(NP15, SPEC, cycle_cost=8.0, forecast_sigma=12.0, n_scenarios=16)

    def fig_monthly(mode):
        fig, axes, t = styled(mode, figsize=(7.9, 4.3), ncols=2)
        left, right = axes
        x = np.arange(len(MC.months))
        labels = [m[5:] for m in MC.months]
        left.bar(
            x - 0.2,
            100 * MC.capture,
            width=0.38,
            color=t["s1"],
            linewidth=0,
            label="perfect forecast",
        )
        left.bar(
            x + 0.2,
            100 * MC.forecast_capture,
            width=0.38,
            color=t["s2"],
            linewidth=0,
            label=f"forecast σ = ${MC.sigma:.0f}/MWh",
        )
        left.set_xticks(x)
        left.set_xticklabels(labels, fontsize=8)
        left.set_ylabel("capture rate (%)")
        left.set_ylim(0, 112)
        title(left, "CAISO NP15, 2025, by month", t)
        legend(left, t, loc="lower left")

        right.scatter(
            MC.spread,
            100 * MC.forecast_capture,
            s=46,
            color=t["s2"],
            edgecolors=t["surface"],
            linewidths=0.7,
            zorder=4,
        )
        for sp, cap, lab in zip(MC.spread, 100 * MC.forecast_capture, labels, strict=True):
            right.annotate(
                lab,
                xy=(sp, cap),
                xytext=(5, -3),
                textcoords="offset points",
                color=t["ink2"],
                fontsize=8,
            )
        fit = np.polyfit(MC.spread, 100 * MC.forecast_capture, 1)
        xs = np.linspace(MC.spread.min(), MC.spread.max(), 50)
        right.plot(xs, np.polyval(fit, xs), color=t["ink2"], linewidth=1.4, linestyle="--")
        right.set_xlabel("TB4 spread ($/MWh)")
        right.set_ylabel("capture rate (%)")
        title(right, "Capture tracks the spread, not the month", t)
        save(fig, "caiso-monthly-capture", mode)

    def fig_sensitivity(mode):
        fs = forecast_sensitivity(NP15.values[: 24 * 120], SPEC, cycle_cost=8.0, n_scenarios=16)
        fig, ax, t = styled(mode, figsize=(7.4, 4.2))
        ax.plot(fs.crps, 100 * fs.capture, color=t["s1"], linewidth=2.4, marker="o", markersize=6)
        for c, cap, sg in zip(fs.crps, 100 * fs.capture, fs.sigma, strict=True):
            ax.annotate(
                f"σ={sg:.0f}",
                xy=(c, cap),
                xytext=(6, 5),
                textcoords="offset points",
                color=t["ink2"],
                fontsize=8,
            )
        ax.set_xlabel("forecast CRPS ($/MWh)")
        ax.set_ylabel("capture rate (%)")
        slope = fs.slope_per_percent()
        title(ax, f"{slope:.2f} capture points per 1% of forecast error removed", t)
        save(fig, "caiso-forecast-sensitivity", mode)
        return fs

    def fig_basis(mode):
        b = nodal_basis(SLAP, NP15, components=SLC, hub_components=NPC)
        r = congestion_risk(b)
        fig, axes, t = styled(mode, figsize=(7.9, 4.2), ncols=2)
        left, right = axes
        hourly = b.by_hour()
        left.bar(np.arange(24), hourly, color=t["s1"], linewidth=0)
        left.axhline(0, color=t["ink"], linewidth=1.0)
        left.set_xlabel("hour of day (UTC)")
        left.set_ylabel("mean basis ($/MWh)")
        title(left, "PG&E Bay sub-LAP against NP15", t)

        finite = b.finite
        right.hist(finite, bins=70, color=t["s1"], linewidth=0)
        right.axvline(
            r["var"], color=t["s2"], linewidth=1.8, linestyle="--", label=f"5% VaR {r['var']:.2f}"
        )
        right.axvline(
            r["cvar"], color=t["ink2"], linewidth=1.8, linestyle=":", label=f"CVaR {r['cvar']:.2f}"
        )
        right.set_xlabel("basis ($/MWh)")
        right.set_ylabel("hours")
        sm = b.summary()
        title(
            right,
            f"congestion {sm['mean_congestion_basis']:.2f} + "
            f"loss {sm['mean_loss_basis']:.2f} = {sm['mean']:.2f}",
            t,
        )
        legend(right, t, loc="upper right")
        save(fig, "caiso-nodal-basis", mode)
        return sm, r

    for mode in ("light", "dark"):
        fig_monthly(mode)
        fs = fig_sensitivity(mode)
        sm, r = fig_basis(mode)
    return {
        "capture_perfect": float(MC.achieved.sum() / MC.bound.sum()),
        "capture_forecast": float(MC.forecast.sum() / MC.bound.sum()),
        "points_per_percent": fs.slope_per_percent(),
        "basis": sm,
        "congestion_risk": r,
    }
