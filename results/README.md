# Stored results

| folder | content | written by |
|---|---|---|
| `regime_scan/` | how the benchmark parameters were chosen | `rpbench.benchmarks.regime_scan` |
| `phase1/` | exact singlet yield | `rpbench.classical.run_phase1` |
| `phase2/` | Trotter convergence and cost of the three routes | `rpbench.circuits.run_phase2` |
| `phase3/` | visibility against fidelity under simulated gate noise | `rpbench.benchmarks.run_phase3` |
| `phase4/` | IBM device noise models with ZNE and PEC | `rpbench.benchmarks.run_phase4` |
| `phase5/` | scores of the 16 hardware runs | `rpbench.hardware.score` |
| `phase5/analysis/` | calibration, readout correction, mirror asymmetry, coherent-error fit, replays, RB | the other modules in `rpbench.hardware` |
| `phase6/` | 8 and 12 qubits | `rpbench.benchmarks.run_phase6` |

`verifier.json` lists every automatic check with the measured number and its threshold. Phase 4 does not pass, on
purpose: it asks for a statistically clear improvement for every route and mitigation method, and most
improvements are within noise.

`phase5/analysis/idle_fit_*.json` are fits of one rotation per qubit and idle window to the idle-control runs. They
were made with a one-off script that was not kept, so they are the only records here that cannot be regenerated.
