# Roadmap

## v0.1
- [x] Battery spec with explicit efficiency and SOC limits
- [x] Perfect-foresight arbitrage LP (HiGHS)
- [x] Throughput degradation and reversal-based cycle counting
- [x] Capture-rate metric

## v0.2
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

## v0.3 - risk, co-location, and benchmarks worth quoting (current)
- [x] Mean-CVaR dispatch through the Rockafellar-Uryasev linear form
- [x] Mean-CVaR efficient frontier, with the premium reported per point
- [x] Ancillary awards inside the stochastic program, non-anticipative across
      the auction window
- [x] Co-located solar plus storage with interconnection and investment tax
      credit charging constraints
- [x] TB2/TB4 benchmarks, efficiency-adjusted, measured against what the LP
      actually takes
- [x] Revenue stacks normalized per MW-year and per MWh-year

## v0.4 - real markets
- [ ] ERCOT MIS and CAISO OASIS loaders (DA, RT, AS clearing prices)
- [ ] Nodal basis and congestion risk
- [ ] RL baseline (SAC) scored on the same capture-rate basis
- [ ] Published monthly capture rates for ERCOT 2024-2026
- [ ] Sensitivity study: capture rate gained per 1% forecast improvement
- [ ] Scenarios from `nodal` and `firm` wired end to end, so the value of a
      better forecast is measured in dispatch dollars rather than in CRPS

## Deliberately not planned

- **A VaR-constrained program.** Value at risk is not convex, so optimizing it
  needs binaries, and it is blind to how bad the tail beyond it is. CVaR is
  coherent, linear, and answers the question VaR is usually asked in place of.
- **A default `cycle_cost`.** Throughput is not free, and a model that prices
  it at zero will find ways to exploit that - but the right number depends on
  chemistry, warranty and duty cycle. The library warns when the assumption
  is doing damage rather than guessing on the user's behalf.
