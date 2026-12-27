# Readout correction from same-day calibration

Tensor-product assignment-matrix inversion per measured qubit, calibration in force at submission; same decode and
verdict as the raw analysis (V_fit > 3 sigma AND shape correlation with the Trotter-limited reference > 0.5).

| run | route | steps | level raw -> corr | V_fit raw -> corr (sd) | corr raw -> corr | kept(t_max) raw -> corr | verdict raw -> corr |
|---|---|---|---|---|---|---|---|
| ibm_fez__minimal | haberkorn | 16 | 0.740 -> 0.740 | 0.0507 -> 0.0523 (0.0036) | -0.67 -> -0.67 | 1.0000 -> 1.0000 | FAIL -> FAIL |
| ibm_kingston__minimal | haberkorn | 16 | 0.445 -> 0.444 | 0.0789 -> 0.0798 (0.0085) | +0.81 -> +0.82 | 1.0000 -> 1.0000 | PASS -> PASS |
| ibm_kingston__zne_partial | haberkorn | 16 | 0.447 -> 0.446 | 0.1142 -> 0.1154 (0.0086) | +0.95 -> +0.95 | 1.0000 -> 1.0000 | PASS -> PASS |
| ibm_fez__fez_avoid23 | haberkorn | 16 | 0.770 -> 0.774 | 0.0317 -> 0.0318 (0.0035) | +0.89 -> +0.89 | 1.0000 -> 1.0000 | PASS -> PASS |
| ibm_kingston__minimal_raw | haberkorn | 16 | 0.846 -> 0.851 | 0.0628 -> 0.0633 (0.0035) | +0.98 -> +0.98 | 1.0000 -> 1.0000 | PASS -> PASS |
| ibm_kingston__route3_raw | post_selection | 16 | 0.747 -> 0.750 | 0.0819 -> 0.0829 (0.0145) | -0.48 -> -0.48 | 0.0002 -> 0.0002 | FAIL -> FAIL |
| ibm_kingston__route1_idle | haberkorn | 16 | 0.686 -> 0.693 | 0.1090 -> 0.1088 (0.0034) | -0.66 -> -0.66 | 1.0000 -> 1.0000 | FAIL -> FAIL |
| ibm_kingston__route1_r3layout | haberkorn | 16 | 0.828 -> 0.837 | 0.0681 -> 0.0692 (0.0031) | +0.84 -> +0.84 | 1.0000 -> 1.0000 | PASS -> PASS |
| ibm_kingston__route3_rerun | post_selection | 16 | 0.830 -> 0.836 | 0.0611 -> 0.0613 (0.0138) | +0.63 -> +0.63 | 0.0004 -> 0.0004 | PASS -> PASS |
| ibm_kingston__route1_idle_dd | haberkorn | 16 | 0.721 -> 0.727 | 0.0222 -> 0.0229 (0.0036) | +0.20 -> +0.21 | 1.0000 -> 1.0000 | FAIL -> FAIL |
| ibm_kingston__route3_dd | post_selection | 16 | 0.715 -> 0.719 | 0.0421 -> 0.0429 (0.0126) | +0.39 -> +0.40 | 0.0005 -> 0.0005 | FAIL -> FAIL |
| ibm_kingston__route3_dd_8 | post_selection | 8 | 0.769 -> 0.771 | 0.0728 -> 0.0735 (0.0137) | +0.69 -> +0.69 | 0.0006 -> 0.0006 | PASS -> PASS |
| ibm_kingston__minimal_raw_r2 | haberkorn | 16 | 0.846 -> 0.853 | 0.0638 -> 0.0643 (0.0029) | +0.99 -> +0.99 | 1.0000 -> 1.0000 | PASS -> PASS |
| ibm_kingston__route3_dd_8_r2 | post_selection | 8 | 0.780 -> 0.777 | 0.0654 -> 0.0656 (0.0143) | +0.62 -> +0.62 | 0.0003 -> 0.0002 | PASS -> PASS |
| ibm_kingston__route3_dd_8_r3 | post_selection | 8 | 0.797 -> 0.794 | 0.0695 -> 0.0699 (0.0141) | +0.72 -> +0.73 | 0.0004 -> 0.0004 | PASS -> PASS |
| ibm_marrakesh__marrakesh6 | haberkorn | 16 | 0.669 -> 0.671 | 0.1139 -> 0.1135 (0.0041) | +0.97 -> +0.97 | 1.0000 -> 1.0000 | PASS -> PASS |
