# Roadmap

## v0.1
- [x] Battery spec with explicit efficiency and SOC limits
- [x] Perfect-foresight arbitrage LP (HiGHS)
- [x] Throughput degradation and reversal-based cycle counting
- [x] Capture-rate metric

## v0.2 (current)
- [x] Two-stage, two-settlement stochastic program over RT price scenarios
- [x] Value of the stochastic solution (VSS) against the mean-price plan
- [x] Ancillary co-optimization with headroom *and* energy-sufficiency limits
- [x] ERCOT product stack (RegUp, RegDn, RRS, ECRS, Non-Spin)
- [x] ASTM E1049 rainflow counting with depth-dependent fade and $/MWh marginal cost
- [x] Rolling-intrinsic policy with state carry-over
- [x] Backtest harness reporting capture rate by block against an
      inventory-matched oracle
- [x] Non-anticipative two-stage physical dispatch (`two_stage_physical`)
- [x] `filt.ScenarioSet` intake with unit checking, plus k-means scenario
      reduction that preserves tail clusters
- [x] `StochasticRolling` policy; forecast-skill-to-revenue study

## v0.3 - real markets, real comparisons
- [ ] ERCOT MIS and CAISO OASIS loaders (DA, RT, AS clearing prices)
- [ ] AS awards inside the stochastic program (currently deterministic only)
- [ ] State-of-charge-aware AS bidding across the full 24-hour award window
- [ ] RL baseline (SAC) scored on the same capture-rate basis
- [ ] Published monthly capture rates for ERCOT 2024-2026

## v0.4
- [ ] Nodal basis and congestion risk
- [ ] Co-located solar + storage with ITC charging constraints
- [ ] Sensitivity study: capture rate gained per 1% forecast improvement
