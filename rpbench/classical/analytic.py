"""Closed-form limits of the Haberkorn radical pair used as ground-truth anchors.

All formulas were derived by hand for this repository and are checked by the tests
against the numerical solver, and the solver against them; they are the "analytic
limit at J = D = 0" the Phase 1 verifier requires (tolerance 1e-6).

(a) Delta-g mechanism, no nuclei, J = D = 0: the pair mixes S <-> T0 at Delta = w1 - w2.
    p_S(t) = cos^2(Delta t / 2)
    Phi_S  = k_S (k_T (k_S + k_T) + Delta^2) / ((k_S + k_T)(k_S k_T + Delta^2))
    (solve (iH_eff) X + X (iH_eff)^dag = |S><S| on the {S, T0} block; Phi_S = k_S X_SS).
    For k_S = k_T = k this is (1/2)[1 + k^2/(k^2 + Delta^2)].

(b) One spin-1/2 nucleus with isotropic coupling a on S1, zero field, J = D = 0,
    k_S = k_T = k (so the decay factors out as e^{-kt}):
    p_S(t) = 5/8 + 3/8 cos(a t),     Phi_S = 5/8 + 3/8 k^2 / (k^2 + a^2).
"""
from __future__ import annotations

import numpy as np


def p_s_delta_g(delta: float, t: np.ndarray | float) -> np.ndarray | float:
    return np.cos(0.5 * delta * np.asarray(t)) ** 2


def phi_s_delta_g(delta: float, k_S: float, k_T: float) -> float:
    return k_S * (k_T * (k_S + k_T) + delta**2) / ((k_S + k_T) * (k_S * k_T + delta**2))


def p_s_one_nucleus_zero_field(a: float, t: np.ndarray | float) -> np.ndarray | float:
    return 5.0 / 8.0 + 3.0 / 8.0 * np.cos(a * np.asarray(t))


def phi_s_one_nucleus_zero_field(a: float, k: float) -> float:
    return 5.0 / 8.0 + 3.0 / 8.0 * k**2 / (k**2 + a**2)
