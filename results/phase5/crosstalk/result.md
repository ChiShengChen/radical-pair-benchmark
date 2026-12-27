# Crosstalk test on ibm_fez hub qubit 23 (neighbours 16, 22, 24 driven with N sx each)

Expectation values of the hub after preparation in |0>: <Z> = 1 - 2 p1(Z), <X> = 1 - 2 p1(X), <Y> = 1 - 2 p1(Y).

| N | mode | <Z> | <X> | <Y> | Bloch length |
|---|---|---|---|---|---|
| 0 | drive | +0.734 | -0.116 | -0.057 | 0.745 |
| 0 | idle | +0.724 | -0.074 | -0.071 | 0.731 |
| 64 | drive | +0.745 | -0.052 | -0.056 | 0.749 |
| 64 | idle | +0.761 | -0.088 | -0.088 | 0.771 |
| 128 | drive | +0.737 | -0.089 | -0.065 | 0.745 |
| 128 | idle | +0.713 | -0.081 | -0.083 | 0.722 |
| 256 | drive | +0.772 | -0.058 | -0.095 | 0.780 |
| 256 | idle | +0.751 | -0.093 | -0.046 | 0.758 |
| 512 | drive | +0.752 | -0.083 | -0.062 | 0.759 |
| 512 | idle | +0.735 | -0.067 | -0.081 | 0.742 |

max |<Z>_drive - <Z>_idle| over N = 0.024 (shot noise sigma ~ 0.045 per value)
A rotation about an axis in the xy plane tilts <Z> away from 1 and produces <X>/<Y> components that grow with N only in the drive rows.
