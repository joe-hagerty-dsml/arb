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
from arb.policies import ensemble_forecaster, perfect_forecaster  # noqa: E402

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
    for c, cap, s in zip(crps, capture, sigmas):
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
    for i, ((label, spec), colour) in enumerate(zip(batteries.items(), colors)):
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
            x + (i - 1) * width, awards, width=width - 0.02, color=colour, linewidth=0, label=label
        )
        for xi, a in zip(x, awards):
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


FIGURES = {
    "dispatch-schedule": fig_schedule,
    "forecast-value": fig_forecast_value,
    "degradation": fig_degradation,
    "energy-sufficiency": fig_energy_sufficiency,
    "vss": fig_vss,
}


def main():
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
