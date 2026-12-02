# Changelog

All notable changes to `arb` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

