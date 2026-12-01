"""What is a better price forecast worth, in dollars?

Sweeps forecast skill and reports the capture rate each level buys. This is
the cross-repo result the suite exists to produce: `nodal` improves a forecast,
`arb` converts that improvement into revenue.

    python examples/forecast_value.py
"""

from __future__ import annotations

import numpy as np

from arb import BatterySpec, StochasticRolling, ensemble_forecaster, run_backtest
from arb.policies import RollingIntrinsic, perfect_forecaster, persistence_forecaster

try:  # optional: score the ensembles with the same rule nodal ranks on
    from filt.scoring import crps_ensemble
except ImportError:  # pragma: no cover
    crps_ensemble = None


def synthetic_prices(days: int = 30, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = np.arange(days * 24)
    p = 35 + 28 * np.sin(2 * np.pi * (h % 24) / 24 - 1.3) + rng.normal(0, 6, h.size)
    return p + (rng.random(h.size) < 0.004) * rng.exponential(700, h.size)


def main() -> None:
    spec = BatterySpec(power_mw=25, energy_mwh=100)
    prices = synthetic_prices()

    print("Forecast skill -> capture rate (25 MW / 100 MWh, 30 days)\n")
    print(f"{'forecast':<28}{'CRPS':>10}{'capture':>12}{'revenue':>14}")
    print("-" * 64)

    oracle = run_backtest(prices, spec, RollingIntrinsic(perfect_forecaster(prices), 36, 1))
    print(f"{'perfect (upper bound)':<28}{0.0:>10.2f}{oracle.capture_rate:>11.1%}"
          f"{oracle.policy_revenue:>14,.0f}")

    for sigma in (2.0, 5.0, 10.0, 20.0, 40.0):
        fc = ensemble_forecaster(prices, sigma=sigma, n_scen=24, seed=1)
        bt = run_backtest(
            prices, spec,
            StochasticRolling(fc, lookahead_h=24, commit_h=4, max_scenarios=8),
        )
        score = ""
        if crps_ensemble is not None:
            ens = fc(0, 24 * 7)
            score = f"{crps_ensemble(prices[: 24 * 7], ens):.2f}"
        print(f"{'ensemble sigma=' + str(sigma):<28}{score:>10}{bt.capture_rate:>11.1%}"
              f"{bt.policy_revenue:>14,.0f}")

    naive = run_backtest(prices, spec, RollingIntrinsic(persistence_forecaster(prices), 36, 1))
    print(f"{'persistence (point)':<28}{'':>10}{naive.capture_rate:>11.1%}"
          f"{naive.policy_revenue:>14,.0f}")

    print("\nRead this as the value of forecasting work: every point of CRPS")
    print("improvement shows up as capture rate, and capture rate is revenue.")


if __name__ == "__main__":
    main()
