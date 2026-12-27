"""Zero-noise extrapolation by unitary folding of the Trotter segments.

Noise is amplified by replacing every Trotter step U with U (U^dag U)^k, scale factor
lambda = 2k + 1, and the observable (here Phi_S(theta), per angle) is extrapolated to
lambda = 0. State preparation, the recombination-check gadgets, mid-circuit measurements
and readout are *not* folded, so their noise is not extrapolated; this partial folding
is the honest description of what ZNE can do for routes 2 and 3.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from rpbench.circuits.routes import Route, RouteConfig
from rpbench.circuits.simulate import Backend, RouteRun, run_route
from rpbench.params import RadicalPairParams

SCALE_FACTORS = (1, 3, 5)
Extrapolation = Literal["linear", "richardson", "quadratic"]


def extrapolate(scales: np.ndarray, values: np.ndarray, method: Extrapolation = "linear") -> np.ndarray:
    """Extrapolate values (n_scales, ...) to zero noise along axis 0."""
    x = np.asarray(scales, dtype=float)
    y = np.asarray(values, dtype=float)
    flat = y.reshape(len(x), -1)
    if method == "linear":
        A = np.vstack([np.ones_like(x), x]).T
        coef, *_ = np.linalg.lstsq(A, flat, rcond=None)
        out = coef[0]
    elif method == "quadratic":
        A = np.vstack([np.ones_like(x), x, x**2]).T
        coef, *_ = np.linalg.lstsq(A, flat, rcond=None)
        out = coef[0]
    elif method == "richardson":  # Lagrange interpolation evaluated at 0
        w = np.array([np.prod([xj / (xj - xi) for xj in x if xj != xi]) for xi in x])
        out = w @ flat
    else:
        raise ValueError(method)
    return out.reshape(y.shape[1:])


@dataclass
class ZNEResult:
    route: Route
    cfg: RouteConfig
    scales: np.ndarray
    phi_per_scale: np.ndarray             # (n_scales, n_theta)
    phi_per_config_per_scale: np.ndarray  # (n_scales, n_theta, n_configs)
    mitigated: np.ndarray                 # (n_theta,)
    method: Extrapolation
    runs: list[RouteRun]

    @property
    def raw(self) -> np.ndarray:
        return self.phi_per_scale[0]

    @property
    def total_two_qubit_gates(self) -> int:
        return int(sum(r.total_two_qubit_gates for r in self.runs))

    @property
    def total_shots(self) -> int:
        return int(sum(r.total_shots for r in self.runs))


def run_route_zne(route: Route, params: RadicalPairParams, cfg: RouteConfig, shots: int, backend: Backend,
                  scales: tuple[int, ...] = SCALE_FACTORS, thetas: np.ndarray | None = None,
                  method: Extrapolation = "linear", log=None) -> ZNEResult:
    runs = []
    for lam in scales:
        run = run_route(route, params, cfg, shots, backend=backend, fold=lam, thetas=thetas)
        runs.append(run)
        if log is not None:
            log("zne_scale", route=route, scale=lam, V=float((run.phi.max() - run.phi.min()) / run.phi.mean()))
    per_scale = np.array([r.phi for r in runs])
    per_cfg = np.array([r.phi_per_config for r in runs])
    return ZNEResult(route, cfg, np.array(scales), per_scale, per_cfg, extrapolate(np.array(scales), per_scale, method), method, runs)


def bootstrap_zne_visibility(res: ZNEResult, shots: int, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Bootstrap V of the extrapolated curve by binomial resampling of every Phi estimate."""
    rng = np.random.default_rng(seed)
    p = np.clip(res.phi_per_config_per_scale, 0, 1)
    out = np.empty(n_boot)
    for b in range(n_boot):
        samp = rng.binomial(shots, p) / shots
        curve = extrapolate(res.scales, samp.mean(axis=2), res.method)
        out[b] = (curve.max() - curve.min()) / curve.mean()
    return out
