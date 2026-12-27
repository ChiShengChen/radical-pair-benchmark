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
