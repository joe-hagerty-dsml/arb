# Architecture

```
price ScenarioSet (nodal)   ┐
generation ScenarioSet (firm) ├─>  dispatch.py  ->  DispatchResult  ->  metrics.py
battery spec + degradation  ┘
```

## Why perfect foresight ships first

Every storage revenue claim is meaningless without its denominator. v0.1
implements the perfect-foresight LP so that each later strategy - stochastic,
RL, heuristic - reports a **capture rate** against the same upper bound, on
the same prices, with the same efficiency and degradation assumptions.

## Honesty constraints baked into the model

- Efficiency is charged on both legs, so round-trip loss cannot be skipped.
- `simulate_soc` raises rather than clipping when limits are violated.
- `cycle_cost` makes degradation a term in the objective, not a footnote.
