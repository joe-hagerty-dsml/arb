# Roadmap

## v0.1 (scaffold)
- [x] Battery spec with explicit efficiency and SOC limits
- [x] Perfect-foresight arbitrage LP (HiGHS)
- [x] Throughput degradation and reversal-based cycle counting
- [x] Capture-rate metric

## v0.2 - uncertainty and services
- [ ] Two-stage stochastic program over `nodal` price scenarios
- [ ] Ancillary service co-optimization (ERCOT RegUp/RegDown/ECRS/Non-Spin)
- [ ] Full rainflow counting with depth-dependent fade
- [ ] Real-time rolling-intrinsic policy with state carry-over

## v0.3 - the comparison that matters
- [ ] RL baseline (SAC) scored on the same capture-rate basis
- [ ] ERCOT and CAISO backtests, monthly capture rates published
- [ ] Sensitivity: how much capture rate a 1% forecast improvement buys
