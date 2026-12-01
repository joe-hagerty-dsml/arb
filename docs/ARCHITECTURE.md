# Architecture

```
nodal.ScenarioSet (prices) ─┐
firm.ScenarioSet (gen)      ├─> dispatch.py ──> DispatchResult ─┐
battery.py + degradation.py ┘        │                          ├─> metrics.capture_rate
                                     └─> policies.py ──> backtest.py
```

## The three solvers

| Function | Information | Use |
|---|---|---|
| `perfect_foresight` | prices known | upper bound / denominator |
| `dispatch` | prices known, AS co-optimized | day-ahead planning, AS studies |
| `stochastic_dispatch` | DA price known, RT uncertain | two-settlement bidding |

`policies.RollingIntrinsic` is the only one you could actually run: it sees
forecasts, commits a few hours, and carries the state of charge it ends up in.

## Why ancillary services need two constraints

Headroom alone is not enough. A 1-hour battery can offer 25 MW of headroom all
day, but it cannot *deliver* 25 MW of 4-hour Non-Spin - it runs out of energy.
`dispatch` therefore imposes both inverter headroom and energy sufficiency over
each product's `duration_h`. Omitting the second constraint is the standard way
AS revenue gets overstated.

## Why the LP is linear in degradation

Fade is non-linear in cycle depth, but the dispatch problem is an LP, so it
takes a single marginal rate. `DegradationModel.marginal_cost_per_mwh` converts
a depth-dependent power-law life curve into the `$/MWh` figure the optimizer
can price. Counting after the fact with `rainflow_cycles` then tells you what
the realized schedule actually cost.

## Honesty constraints baked in

- Efficiency is charged on both legs; round-trip loss cannot be skipped.
- `simulate_soc` raises rather than clipping on a limit violation.
- Without `terminal_soc`, the optimizer liquidates starting inventory - there
  is a test documenting this, because it silently inflates flat-market revenue.
- Policies settle at realized prices, never at the prices they forecast.
