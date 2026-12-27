# sx accumulation test on ibm_fez

| qubit | N sx | <Z> | <X> |
|---|---|---|---|
| 22 | 0 | +0.998 | -0.020 |
| 22 | 4 | +0.996 | +0.014 |
| 22 | 16 | +0.994 | -0.052 |
| 22 | 64 | +0.972 | -0.088 |
| 22 | 256 | +0.454 | -0.092 |
| 22 | 1024 | +0.774 | -0.079 |
| 23 | 0 | +0.526 | -0.151 |
| 23 | 4 | +0.538 | -0.163 |
| 23 | 16 | +0.515 | -0.203 |
| 23 | 64 | +0.474 | -0.203 |
| 23 | 256 | +0.014 | -0.178 |
| 23 | 1024 | -0.471 | -0.107 |

A coherent sx error eps per pulse rotates |0> by ~N*eps: <Z> = cos(N eps) up to decoherence; a purely
incoherent error only shrinks the Bloch vector monotonically. Compare the hub qubit with the control.
