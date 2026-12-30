# Radical-pair benchmark

**Preprint** · Chi-Sheng Chen (2026). *Radical-pair spin dynamics as an exactly verifiable hardware benchmark
for open-system quantum simulation*. [arXiv:2612.43852](https://arxiv.org/abs/2612.43852) [quant-ph].

A small open-system quantum simulation problem with an exact answer, used to ask whether a quantum computer gets
the *physics* right.

Two electron spins couple to nuclear spins and recombine at a rate that depends on their joint state. The fraction
that recombines as a singlet, the yield Φ_S(θ), depends on the direction θ of a magnetic field. For 4 qubits the
curve can be computed exactly, so a device can be scored on two questions:

1. **Is the angular dependence there?** The fitted visibility V_fit must exceed 3 standard deviations of its shot noise.
2. **Is it the right way up?** The measured curve must correlate (> 0.5) with the noise-free result of the same circuits.

The second question matters. One processor returned a clear signal with a high yield level and a dip where there
should be a peak.

![Six hardware runs](figures/fig4b_phi_theta_hardware.png)

*In panels with "folds 1" no error mitigation was run and the "ZNE" curve is the raw curve.*

## Results on IBM hardware

| device | circuit | level | V_fit | noise-free V_fit | shape correlation | verdict |
|---|---|---|---|---|---|---|
| ibm_kingston | route 1, 16 steps | 0.846 | 0.063 ± 0.003 | 0.098 | +0.98 | pass |
| ibm_marrakesh | route 1, 16 steps, 6 angles | 0.669 | 0.114 ± 0.004 | 0.091 | +0.97 | pass |
| ibm_fez | route 1, 16 steps | 0.740 | 0.051 ± 0.004 | 0.098 | −0.67 | **fail, inverted** |
| ibm_fez | the same without the faulty qubit 23 | 0.770 | 0.032 ± 0.004 | 0.098 | +0.89 | pass |
| ibm_kingston | route 1 with idle time added | 0.686 | 0.109 ± 0.003 | 0.098 | −0.66 | **fail, inverted** |
| ibm_kingston | route 3, 8 steps, dynamical decoupling | 0.769 | 0.073 ± 0.013 | 0.094 | +0.69 | pass |

Route 1 uses unitary circuits and a classical decay kernel, route 2 a quantum-jump unravelling (simulated only),
route 3 post-selection on mid-circuit measurements. All 16 runs are in `data/hardware/`.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock      # the versions used for the paper; optional
pip install -e ".[dev]"
```

Install with `-e`: the code reads `data/` and writes `results/` next to the package.

## Check the preprint results

The 16 hardware runs described in [v1, Section 10](https://arxiv.org/pdf/2612.43852v1#page=16) are available in
software version 1.0.0 at [commit `0d4fd03`](https://github.com/ChiShengChen/radical-pair-benchmark/tree/0d4fd035e6619f4e894a2a0b12f70173d062e60f).

No quantum computer or account is needed. Each command takes from seconds to about a minute.

```bash
pytest -q                                          # physics, circuits, decoding, stored data
python -m rpbench.hardware.score --check           # all 16 scores from the measured counts
python -m rpbench.hardware.calibration readout     # effect of readout errors
python -m rpbench.hardware.coherent_fit            # which coherent error looks like the ibm_fez run
python -m rpbench.hardware.mirror_asymmetry --runs --scan
python -m rpbench.hardware.replay noise-model --model Fez --run ibm_fez__minimal
python -m rpbench.integrity                        # checks on the simulation results
python -m rpbench.figures.make_figures             # every figure and Table 1
```

`python -m rpbench.integrity` ends with exit code 1 because the phase 4 check fails; see `results/README.md`.
`python run_pipeline.py` repeats the simulations too. Phase 3 takes about half an hour, phase 4
several hours.

## Score your own device

On IBM Quantum, with your credentials saved in the Qiskit runtime client:

```bash
python -m rpbench.hardware.run_hardware plan   --tier minimal_raw --backends <backend>
python -m rpbench.hardware.run_hardware submit --tier minimal_raw --backends <backend> --confirm
python -m rpbench.hardware.run_hardware retrieve
python -m rpbench.hardware.score --run <backend>__minimal_raw
```

`submit` spends QPU time on your account (200 circuits of 800 shots, about 50 seconds) and does nothing without
`--confirm`.

For any other device, build the circuits with `rpbench.circuits.routes.route1_circuits`, run them, and store the
counts with `rpbench.hardware.dataset.save_run`. `test_a_new_run_can_be_stored_and_scored` in
`tests/test_stored_runs.py` is a complete example with a simulator.

## Limits

- The parameters are scaled to fit current hardware (2 mT field, 5.7 ns lifetime). They do not describe
  cryptochrome or any other molecule, and nothing here shows a biological effect.
- Four qubits are easy to simulate classically. The benchmark tests correctness, not advantage.
- Few repeats: two configurations were repeated (2 and 3 runs); the others ran once.
- The shape criterion was added after the inverted ibm_fez run and then applied to all runs.
- A pass does not mean a small error: ibm_fez without qubit 23 passes at a third of the reference visibility.
- The 8-qubit tiers and the Estimator tiers are implemented but have not run on hardware.

## Layout

```
rpbench/classical/    exact solvers        rpbench/hardware/   submit, score and analyse device runs
rpbench/circuits/     the three routes     rpbench/figures/    figures and tables
rpbench/benchmarks/   score, noise, scaling   data/            measured counts and submitted circuits
rpbench/mitigation/   ZNE, PEC, noise models  results/         stored results of every stage
```

## Licence and citation

Code: BSD-3-Clause (`LICENSE`). Data and results: CC BY 4.0 (`data/README.md`).

If you use the benchmark or its data, please cite the preprint using [BibTeX](CITATION.bib)
or [CITATION.cff](CITATION.cff).

The bird and brain drawing (`rpbench/figures/assets/robin_brain.png`) was made with OpenAI's image generator.

Claude (Anthropic) was used as a coding agent for most of the code and analysis. The author is responsible for the
content. We acknowledge the use of IBM Quantum services for this work. The views expressed are those of the author
and do not reflect the official policy or position of IBM or the IBM Quantum team.
