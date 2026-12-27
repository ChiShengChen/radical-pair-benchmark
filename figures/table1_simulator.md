# Table 1 (simulator version): benchmark score V by device model x route x mitigation

| device model | route | n_steps | mitigation | V | 95% CI | V_ideal (Trotter-limited) | V_exact | |V - V_ideal| | 2q gates (total) | shots (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| Sherbrooke | haberkorn | 16 | raw | 0.0519 | [0.0474, 0.0599] | 0.0735 | 0.0691 | 0.0216 | 6.69e+04 | 5.47e+06 |
| Sherbrooke | haberkorn | 16 | ZNE | 0.0577 | [0.0527, 0.0669] | 0.0735 | 0.0691 | 0.0158 | 5.95e+05 | 1.64e+07 |
| Sherbrooke | haberkorn | 4 | raw (PEC depth) | 0.0318 | [0.0301, 0.0337] | 0.0411 | 0.0691 | 0.0093 | 9.88e+03 | 3.04e+07 |
| Sherbrooke | haberkorn | 4 | PEC | 0.0406 | [0.0429, 0.0648] | 0.0411 | 0.0691 | 0.0005 | 5.07e+06 | 6.08e+07 |
| Sherbrooke | quantum_jump | 16 | raw | 0.0681 | [0.0625, 0.0788] | 0.0709 | 0.0691 | 0.0028 | 3.75e+04 | 6.08e+05 |
| Sherbrooke | quantum_jump | 16 | ZNE | 0.0415 | [0.0334, 0.0543] | 0.0709 | 0.0691 | 0.0294 | 2.06e+05 | 1.82e+06 |
| Sherbrooke | quantum_jump | 4 | raw (PEC depth) | 0.0134 | [0.0114, 0.0169] | 0.0420 | 0.0691 | 0.0286 | 1.52e+04 | 6.08e+06 |
| Sherbrooke | quantum_jump | 4 | PEC | 0.2986 | [0.2986, 0.2986] | 0.0420 | 0.0691 | 0.2565 | 7.8e+06 | 1.22e+07 |
| Sherbrooke | post_selection | 16 | raw | 0.0445 | [0.0432, 0.0540] | 0.0741 | 0.0691 | 0.0296 | 7.42e+04 | 5.47e+06 |
| Sherbrooke | post_selection | 16 | ZNE | 0.0470 | [0.0452, 0.0589] | 0.0741 | 0.0691 | 0.0271 | 6.6e+05 | 1.64e+07 |
| Sherbrooke | post_selection | 4 | raw (PEC depth) | 0.0290 | [0.0283, 0.0316] | 0.0417 | 0.0691 | 0.0126 | 1.5e+04 | 3.04e+07 |
| Sherbrooke | post_selection | 4 | PEC | 0.0524 | [0.0684, 0.1899] | 0.0417 | 0.0691 | 0.0107 | 7.72e+06 | 6.08e+07 |
| Torino | haberkorn | 16 | raw | 0.0594 | [0.0571, 0.0690] | 0.0735 | 0.0691 | 0.0142 | 6.69e+04 | 5.47e+06 |
| Torino | haberkorn | 16 | ZNE | 0.0654 | [0.0630, 0.0778] | 0.0735 | 0.0691 | 0.0082 | 5.95e+05 | 1.64e+07 |
| Torino | haberkorn | 4 | raw (PEC depth) | 0.0363 | [0.0350, 0.0388] | 0.0411 | 0.0691 | 0.0047 | 9.73e+03 | 3.04e+07 |
| Torino | haberkorn | 4 | PEC | 0.0400 | [0.0372, 0.0534] | 0.0411 | 0.0691 | 0.0011 | 4.99e+06 | 6.08e+07 |
| Torino | quantum_jump | 16 | raw | 0.0257 | [0.0222, 0.0374] | 0.0709 | 0.0691 | 0.0451 | 3.75e+04 | 6.08e+05 |
| Torino | quantum_jump | 16 | ZNE | 0.0284 | [0.0238, 0.0417] | 0.0709 | 0.0691 | 0.0425 | 2.06e+05 | 1.82e+06 |
| Torino | quantum_jump | 4 | raw (PEC depth) | 0.0198 | [0.0187, 0.0230] | 0.0420 | 0.0691 | 0.0222 | 1.75e+04 | 6.08e+06 |
| Torino | quantum_jump | 4 | PEC | 0.1917 | [0.1917, 0.1917] | 0.0420 | 0.0691 | 0.1497 | 8.97e+06 | 1.22e+07 |
| Torino | post_selection | 16 | raw | 0.0571 | [0.0544, 0.0678] | 0.0741 | 0.0691 | 0.0170 | 7.42e+04 | 5.47e+06 |
| Torino | post_selection | 16 | ZNE | 0.0571 | [0.0572, 0.0707] | 0.0741 | 0.0691 | 0.0170 | 6.6e+05 | 1.64e+07 |
| Torino | post_selection | 4 | raw (PEC depth) | 0.0381 | [0.0364, 0.0408] | 0.0417 | 0.0691 | 0.0036 | 1.34e+04 | 3.04e+07 |
| Torino | post_selection | 4 | PEC | 0.0463 | [0.0390, 0.0598] | 0.0417 | 0.0691 | 0.0046 | 6.86e+06 | 6.08e+07 |

CI = 95 % bootstrap (binomial resampling for raw/ZNE; disjoint PEC sample subsets). `nan` = the PEC sample budget was too small for this gamma^N and the resamples were unphysical. V_ideal is the Trotter-limited value of the same circuit configuration, the reference any mitigation should reach.

## Companion: fit-based visibility V_fit (even-harmonic least squares; not inflated by estimator noise)

V range noise floor = V of the *ideal* curve plus zero-mean noise of the size actually present (raw: binomial shot noise; mitigated: the measured spread of the mitigated curve about the ideal). A range-statistic V close to its floor is noise, not physics.

| device model | route | method | n_steps | V_fit raw | V_fit mitigated | V_fit ideal | V floor (raw shots) | V floor (mitigated spread) |
|---|---|---|---|---|---|---|---|---|
| Sherbrooke | haberkorn | ZNE | 16 | 0.0475 | 0.0524 | 0.0739 | 0.0771 | 0.0896 |
| Sherbrooke | haberkorn | PEC | 4 | 0.0300 | 0.0382 | 0.0411 | 0.0771 | 0.0471 |
| Sherbrooke | post_selection | ZNE | 16 | 0.0445 | 0.0464 | 0.0745 | 0.0777 | 0.0969 |
| Sherbrooke | post_selection | PEC | 4 | 0.0292 | 0.0285 | 0.0417 | 0.0777 | 0.0686 |
| Sherbrooke | quantum_jump | ZNE | 16 | 0.0128 | 0.0095 | 0.0712 | 0.0745 | 0.1273 |
| Sherbrooke | quantum_jump | PEC | 4 | 0.0101 | 0.0141 | 0.0421 | 0.0745 | 0.2091 |
| Torino | haberkorn | ZNE | 16 | 0.0593 | 0.0648 | 0.0739 | 0.0771 | 0.0826 |
| Torino | haberkorn | PEC | 4 | 0.0361 | 0.0388 | 0.0411 | 0.0771 | 0.0461 |
| Torino | post_selection | ZNE | 16 | 0.0556 | 0.0591 | 0.0745 | 0.0777 | 0.0883 |
| Torino | post_selection | PEC | 4 | 0.0348 | 0.0400 | 0.0417 | 0.0777 | 0.0468 |
| Torino | quantum_jump | ZNE | 16 | 0.0183 | 0.0205 | 0.0712 | 0.0745 | 0.1139 |
| Torino | quantum_jump | PEC | 4 | 0.0187 | 0.0843 | 0.0421 | 0.0745 | 0.1660 |

## Hardware rows (IBM Quantum)

Benchmark verdict = anisotropy detected (V_fit raw > 3 sigma) AND the angular shape correlates (> 0.5) with the reference; V_fit alone is sign-blind.

Rows affected by a known artefact are kept and annotated rather than removed.

| backend | run | route | folds | Phi level raw | V_fit raw | sd | shape corr | V_fit ZNE | sd | V_fit noise-free | benchmark | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ibm_fez | minimal | 1 | 1,3 | 0.740 | 0.0507 | 0.0036 | -0.67 | 0.0973 | 0.0056 | 0.0976 | FAIL | Inverted anisotropy, traced to a defective hub qubit (23). |
| ibm_kingston | minimal | 1 | 1,3 | 0.445 | 0.0789 | 0.0080 | +0.81 | 0.0605 | 0.0131 | 0.0976 | PASS | Level affected by a layout artefact at t = 0: the zero-step circuits were placed on a misreading qubit. The shape is valid; use minimal_raw for the level. |
| ibm_kingston | zne_partial | 1 | 1,1.5,2 | 0.447 | 0.1142 | 0.0080 | +0.95 | 0.1510 | 0.0168 | 0.0976 | PASS | Same t = 0 layout artefact as minimal (level only). Noise scales 1, 1.5, 2 by folding part of the Trotter steps. |
| ibm_fez | fez_avoid23 | 1 | 1 | 0.770 | 0.0317 | 0.0035 | +0.89 | 0.0317 | 0.0035 | 0.0976 | PASS | Same device four weeks later with a layout that avoids qubit 23 (hub 143): the shape is correct. |
| ibm_kingston | minimal_raw | 1 | 1 | 0.846 | 0.0628 | 0.0030 | +0.98 | 0.0628 | 0.0030 | 0.0976 | PASS | One pinned layout for every circuit. This is the level and V_fit to quote for ibm_kingston. |
| ibm_kingston | route3_raw | 3 | 1 | 0.747 | 0.0819 | 0.0141 | -0.48 | 0.0819 | 0.0141 | 0.0973 | FAIL | Route 3 (post-selection): inverted. The controls below attribute it to a non-stationary coherent error on the system qubits while they idle. |
| ibm_kingston | route1_idle | 1 | 1 | 0.686 | 0.1090 | 0.0033 | -0.66 | 0.1090 | 0.0033 | 0.0976 | FAIL | Control for route3_raw: route 1 with each ancilla cycle replaced by a 4.4 us idle delay and no mid-circuit measurement. Inverted in the same way. |
| ibm_kingston | route1_r3layout | 1 | 1 | 0.828 | 0.0681 | 0.0033 | +0.84 | 0.0681 | 0.0033 | 0.0976 | PASS | Control for route3_raw: route 1 on the same qubits 40 minutes later passes, so the qubits are sound for gates. |
| ibm_kingston | route3_rerun | 3 | 1 | 0.830 | 0.0611 | 0.0135 | +0.63 | 0.0611 | 0.0135 | 0.0973 | PASS | Route 3 again, same circuits and qubits, 40 minutes after route3_raw: passes narrowly. |
| ibm_kingston | route1_idle_dd | 1 | 1 | 0.721 | 0.0222 | 0.0037 | +0.20 | 0.0222 | 0.0037 | 0.0976 | FAIL | route1_idle with an X-X echo in every idle window: the inversion is gone, and so is most of the contrast (below 3 sigma). |
| ibm_kingston | route3_dd | 3 | 1 | 0.715 | 0.0421 | 0.0123 | +0.39 | 0.0421 | 0.0123 | 0.0973 | FAIL | Route 3 with an X-X echo during every ancilla cycle: no longer inverted, but the shape correlation stays below 0.5. |
| ibm_kingston | route3_dd_8 | 3 | 1 | 0.769 | 0.0728 | 0.0135 | +0.69 | 0.0728 | 0.0135 | 0.0936 | PASS | Route 3 with 8 steps (8 ancilla checks) and the echo: passes. |
| ibm_kingston | minimal_raw_r2 | 1 | 1 | 0.846 | 0.0638 | 0.0030 | +0.99 | 0.0638 | 0.0030 | 0.0976 | PASS | Repeat of minimal_raw four weeks later on the same qubits. |
| ibm_kingston | route3_dd_8_r2 | 3 | 1 | 0.780 | 0.0654 | 0.0136 | +0.62 | 0.0654 | 0.0136 | 0.0936 | PASS | Repeat of route3_dd_8, same day, same qubits. |
| ibm_kingston | route3_dd_8_r3 | 3 | 1 | 0.797 | 0.0695 | 0.0133 | +0.72 | 0.0695 | 0.0133 | 0.0936 | PASS | Repeat of route3_dd_8, same day, same qubits. |
| ibm_marrakesh | marrakesh6 | 1 | 1 | 0.669 | 0.1139 | 0.0045 | +0.97 | 0.1139 | 0.0045 | 0.0910 | PASS | Third device, 6 angles instead of 10. |
