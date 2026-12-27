# Data

Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Everything under `data/` and `results/`
was measured or computed for this project.

## `hardware/`: 16 runs on three IBM Heron processors, October and November 2026

`<backend>__<run>.json.gz` holds the plan of a run, its IBM job ids, and one record per circuit with the measured
counts. `circuits/<backend>__<run>.qpy.gz` holds the transpiled circuits that were submitted, in the same order.
The format is described in `rpbench/hardware/dataset.py`; `notes.json` has one line on each run.

```python
from rpbench.hardware.dataset import load_run, load_circuits
run = load_run("ibm_fez__minimal")
run["circuits"][0]["counts"], run["circuits"][0]["measured_qubits"]
load_circuits("ibm_fez__minimal")[0].draw()
```

## `hardware/rb/` and `hardware/qubit_tests/`

Plans, sequence lengths and calibration values of two randomised-benchmarking jobs, one crosstalk test and one
pulse-accumulation test. The raw counts of these four jobs were not kept. Survival probabilities and expectation
values are in `results/phase5/`.
