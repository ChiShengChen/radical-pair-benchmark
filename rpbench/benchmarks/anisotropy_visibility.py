"""The benchmark score.

    V = (Phi_max - Phi_min) / Phi_mean

computed over the theta sweep of the singlet yield. V is dimensionless, hardware- and
mitigation-agnostic, and equals 0 for any pipeline that has lost the angle dependence
(isotropic model, fully depolarised device, or a bug), which is what makes it stricter
than a fidelity: fidelity can stay high while the few-percent modulation is gone.
"""
from __future__ import annotations

import os
from typing import Literal

import numpy as np

Score = Literal["range", "fit"]


def selected_score() -> Score:
    """Which definition the verifiers treat as *the* benchmark score. The default is
    the fit-based V_fit, because the range statistic is inflated by estimator variance. RPBENCH_SCORE=range
    selects the range statistic instead.
    Both are always computed and reported; the selection only decides which checks are blockers."""
    v = os.environ.get("RPBENCH_SCORE", "fit").lower()
    if v not in ("range", "fit"):
        raise ValueError(f"RPBENCH_SCORE must be 'range' or 'fit', got {v!r}")
    return v  # type: ignore[return-value]


def benchmark_score(theta_rad: np.ndarray, curve: np.ndarray, score: Score | None = None) -> float:
    return visibility(curve) if (score or selected_score()) == "range" else visibility_fit(theta_rad, curve)


def visibility(curve: np.ndarray) -> float:
    c = np.asarray(curve, dtype=float)
    if c.ndim != 1 or c.size < 2:
        raise ValueError("need a 1-D curve with >= 2 angles")
    if c.mean() <= 0:
        raise ValueError("mean yield must be positive")
    return float((c.max() - c.min()) / c.mean())


def visibility_or_nan(curve: np.ndarray) -> float:
    """For bootstrap resamples of signed (PEC) estimates, which can be unphysical: nan instead of raising."""
    c = np.asarray(curve, dtype=float)
    if c.ndim != 1 or c.size < 2 or not np.all(np.isfinite(c)) or not (0.05 < c.mean() < 1.05):
        return float("nan")  # yields live in [0, 1]; a mean outside is an unphysical resample
    return float((c.max() - c.min()) / c.mean())


def visibility_bootstrap(phi_per_config: np.ndarray, shots_per_point: int, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(V, lower 95 %, upper 95 %) from binomial resampling of each Phi estimate.
    phi_per_config: (n_theta, n_configs) yield estimates, each from `shots_per_point` shots."""
    rng = np.random.default_rng(seed)
    p = np.clip(np.asarray(phi_per_config, dtype=float), 0.0, 1.0)
    Vs = np.empty(n_boot)
    for b in range(n_boot):
        samp = rng.binomial(shots_per_point, p) / shots_per_point
        Vs[b] = visibility(samp.mean(axis=1))
    return visibility(p.mean(axis=1)), float(np.percentile(Vs, 2.5)), float(np.percentile(Vs, 97.5))


def relative_error(V: float, V_exact: float) -> float:
    return abs(V - V_exact) / V_exact


def visibility_fit(theta_rad: np.ndarray, curve: np.ndarray, n_harmonics: int = 2) -> float:
    """Noise-robust companion to V: least-squares fit of Phi(theta) to 1, cos 2theta, ..., cos 2k theta
    (the curve is symmetric under theta -> pi - theta and theta -> theta + pi, so only even cosine
    harmonics occur) and V_fit = (max - min of the fitted curve) / mean. Zero-mean estimator noise
    leaks into V only through 2k fitted coefficients instead of through the extremes of every point,
    so its upward bias is ~ n_params / n_points of the range statistic's."""
    th = np.asarray(theta_rad, dtype=float)
    c = np.asarray(curve, dtype=float)
    A = np.column_stack([np.ones_like(th)] + [np.cos(2 * k * th) for k in range(1, n_harmonics + 1)])
    coef, *_ = np.linalg.lstsq(A, c, rcond=None)
    fit = A @ coef
    return float((fit.max() - fit.min()) / fit.mean())
