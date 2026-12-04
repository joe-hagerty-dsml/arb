# Changelog

All notable changes to `arb` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0]

### Added

**Risk** (`arb.risk`)
- `cvar_dispatch` - mean-CVaR dispatch through the Rockafellar-Uryasev linear
  form, with scenario recourse, non-anticipativity over the committed window,
  and ancillary co-optimization inside the stochastic program.
- `risk_frontier` - the mean-CVaR efficient frontier, with the expected
  revenue forgone against the risk-neutral point reported alongside each
  point.
- Ancillary awards are non-anticipative over the whole horizon by default,
  because capacity is sold day-ahead and cannot be re-bid once real-time
  prices are known.

**Co-located generation and storage** (`arb.colocated`)
- `colocated_dispatch` - a generator and a battery behind one point of
  interconnection, co-optimized subject to the POI export limit, the
  investment tax credit's grid-charging share, and a single-inverter power
  constraint.
- `generation_only_revenue` - the counterfactual, because the number a
  developer needs is the uplift over the plant they would have built anyway.
- Reports the spill recovered, the grid-charging share, and the uplift.

**Metrics** (`arb.metrics`)
- `tb_spread` - the TB2/TB4 industry benchmark, with an efficiency-adjusted
  variant and documentation of why it is not a capture-rate denominator.
- `equivalent_full_cycles`, `realized_round_trip`, `annualize`, and
  `RevenueStack`, which normalizes to USD per MW-year against a per-kW
  capital cost.

### Fixed
- `docs/figures/make_figures.py` had three `zip()` calls without `strict=`,
  which CI lints. The build was failing on a rule the source already obeyed
  everywhere else.

### Notes
- **A ratio constraint can be gamed.** The grid-charging limit is a share of
  total charging energy, so a model with no cost of throughput relaxes it by
  cycling energy pointlessly to grow the denominator - charging from the
  plant and discharging in the same hour. The schedule is optimal for the
  problem as stated and is not operable. `colocated_dispatch` adds a
  single-inverter constraint, breaks the interconnection-saturation tie with
  a negligible throughput penalty, and raises a `RuntimeWarning` naming the
  megawatt-hours involved when the behavior survives. The remedy is a
  realistic `cycle_cost`; the threshold is not a constant, so none is chosen
  on the user's behalf.

## [Unreleased]

## [0.2.0]

### Added
- Two-stage, two-settlement `stochastic_dispatch` over real-time price
  scenarios, and `value_of_stochastic_solution`.
- `two_stage_physical`: non-anticipative physical commitment with recourse.
- Ancillary co-optimization with headroom *and* energy-sufficiency limits;
  ERCOT product stack included.
- ASTM E1049 rainflow counting with depth-dependent fade and a marginal
  cost per MWh suitable for a linear objective.
- `RollingIntrinsic` and `StochasticRolling` policies; capture-rate backtests.
- `arb.studies.run_sweep` for parallel parameter and fleet studies.

### Changed
- Dispatch reformulated with state of charge as an explicit per-period
  variable and a sparse balance constraint. The previous cumulative-sum form
  was dense and O(n^2): a two-year hourly horizon required about 19.6 GB and
  could not complete. Peak memory is now 0.19 GB for the same problem.

### Fixed
- Block capture rates compared against an inventory-matched oracle, so a block
  entered with a full battery can no longer exceed 100%.

## [0.1.0]

### Added
- Battery model with explicit efficiency and state-of-charge limits.
- Perfect-foresight arbitrage linear program.
- Throughput degradation accounting and the capture-rate metric.

