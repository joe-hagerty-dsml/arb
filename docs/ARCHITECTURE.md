# Architecture

```
nodal.ScenarioSet (prices) ─┐
firm.ScenarioSet (gen)      ├─> dispatch.py  ──┐
battery.py + degradation.py ┘   risk.py        ├─> DispatchResult ─┐
                                colocated.py ──┘                   ├─> metrics
                                     │                             │
                                     └─> policies.py ──> backtest.py
```

## Choosing a solver

| Function | Information available | Objective | Use |
|---|---|---|---|
| `perfect_foresight` | prices known | revenue | upper bound / denominator |
| `dispatch` | prices known, AS co-optimized | revenue | day-ahead planning, AS studies |
| `stochastic_dispatch` | DA price known, RT uncertain | expected revenue | two-settlement bidding |
| `two_stage_physical` | scenarios, committed window | expected revenue | what a rolling policy needs |
| `cvar_dispatch` | scenarios, committed window | mean and CVaR | a single asset with a covenant |
| `colocated_dispatch` | prices and generation | revenue at the POI | a battery behind a plant |

`policies.RollingIntrinsic` and `policies.StochasticRolling` are the only ones
you could actually run: they see forecasts, commit a few hours, and carry the
state of charge they end up in.

## Why risk is a separate module and not a flag

`cvar_dispatch` could have been `two_stage_physical(risk_aversion=...)`, and
was not, for one reason: the risk-neutral program must stay the reference
point. Every number on the mean-CVaR frontier is measured against
`risk_aversion = 0`, and the test suite asserts that limit reproduces
`two_stage_physical` to solver tolerance. Keeping them as separate call sites
makes the equivalence something that is *checked* rather than something that is
true by construction and therefore unfalsifiable.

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

## Why the co-located problem is not just dispatch with extra prices

Two constraints exist there and nowhere else, and both change the answer:

- **The interconnection limit** makes energy above it worth *zero* rather than
  the spot price, which is the battery's single largest revenue stream on an
  over-built project and is invisible to a standalone model.
- **The grid-charging share** is a *ratio*, and a ratio can be relaxed by
  inflating its denominator. A model with free throughput will cycle energy to
  no purpose to do exactly that. The module adds a single-inverter constraint,
  breaks the interconnection-saturation tie with a negligible throughput
  penalty, and warns - naming the megawatt-hours - when the behavior survives.

## Honesty constraints baked in

- Efficiency is charged on both legs; round-trip loss cannot be skipped.
- `simulate_soc` raises rather than clipping on a limit violation.
- Without `terminal_soc`, the optimizer liquidates starting inventory - there
  is a test documenting this, because it silently inflates flat-market revenue.
- Policies settle at realized prices, never at the prices they forecast.
- Ancillary awards inside the stochastic program are non-anticipative over the
  auction window; shortening it lets the model re-bid with hindsight.
- Charging and discharging share one inverter, so their sum is bounded by its
  rating rather than each being bounded separately.
- CVaR is reported from the realized scenario revenues, and the test suite
  checks it against the optimizer's own value - a mismatch would mean the
  objective and the risk constraint had drifted apart.
