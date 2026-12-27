"""Phase 3 verifier.

V is a physics criterion *complementary* to state fidelity. It isolates the anisotropy signal, and the claim under test is that the signal remains
measurable where the output-state fidelity has already collapsed:

    V(p) / V(0)  >=  SURVIVAL_MIN   at the noise level p_half(F_final) where F_final = 1/2.

The study started from the opposite hypothesis ("V decays faster than fidelity", slope ratio >= 2). The
data rejected it; that check is kept as a non-blocking record of what was tested.
A detection-threshold diagnostic reports, per shot budget, the noise level at which V drops below
three times its own statistical error (the number a hardware run has to beat).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import selected_score, visibility, visibility_fit
from rpbench.benchmarks.sensitivity import NOISE_KINDS, half_level, initial_log_slope
from rpbench.results import RESULTS_ROOT, Check
from rpbench.io_hdf5 import load_results

RATIO_MIN = 2.0        # original hypothesis (rejected), reported as a warning
SURVIVAL_MIN = 0.5     # claim under test: V keeps >= 50 % of its value where F_final has halved
TOL_V0 = 5e-3
PHASE3_H5 = RESULTS_ROOT / "phase3" / "phase3.h5"
REFERENCE_SHOTS = (1000, 10000)


def _interp_loglin(levels: np.ndarray, metric: np.ndarray, p: float) -> float:
    """metric at noise level p by linear interpolation in log(p) (p > 0)."""
    x, m = np.asarray(levels, dtype=float), np.asarray(metric, dtype=float)
    ok = x > 0
    if not np.isfinite(p) or p <= 0 or p < x[ok].min():
        return float(m[0])
    if p > x[ok].max():
        return float(m[ok][-1])
    return float(np.interp(np.log(p), np.log(x[ok]), m[ok]))


def _sigma_score(theta: np.ndarray, curve: np.ndarray, shots: int, n_configs: int, score: str, n_boot: int = 300, seed: int = 0) -> float:
    """Statistical error of the score for binomial shot noise on every Phi(theta)."""
    rng = np.random.default_rng(seed)
    n = shots * n_configs
    p = np.clip(curve, 1e-6, 1 - 1e-6)
    fn = visibility if score == "range" else (lambda c: visibility_fit(theta, c))
    return float(np.std([fn(rng.binomial(n, p) / n) for _ in range(n_boot)]))


def check_v_survives_fidelity_loss(results: dict[str, Any] | None = None, path: Path = PHASE3_H5) -> list[Check]:
    """Does V survive where the output-state fidelity has halved? (see the module docstring)"""
    if results is None:
        if not path.exists():
            return [Check(name="phase3_results_present", passed=False, detail=f"{path} missing: run benchmarks.run_phase3")]
        results = load_results(path)
    checks: list[Check] = []
    sel = selected_score()
    theta = np.deg2rad(np.asarray(results["theta_deg"], dtype=float))
    n_configs = 4
    for kind in NOISE_KINDS:
        if kind not in results:
            checks.append(Check(name=f"sweep_present[{kind}]", passed=False, detail="noise type not swept"))
            continue
        r = results[kind]
        lv = np.asarray(r["levels"], dtype=float)
        Fm = np.asarray(r["F_mean"], dtype=float)
        Ff = np.asarray(r["F_final"], dtype=float)
        sF, sFm = initial_log_slope(lv, Ff), initial_log_slope(lv, Fm)
        hF, hFm = half_level(lv, Ff), half_level(lv, Fm)
        for score, key, exact_key in (("range", "V", "V_exact"), ("fit", "V_fit", "V_fit_exact")):
            if key not in r:
                continue
            sev: Literal["blocker", "warning"] = "blocker" if score == sel else "warning"
            V = np.asarray(r[key], dtype=float)
            V_exact = float(results[exact_key])
            d0 = abs(V[0] - V_exact)
            checks.append(Check(name=f"noiseless_pipeline_reproduces_exact[{score}/{kind}]", passed=d0 < TOL_V0, measured=d0, threshold=TOL_V0,
                                severity=sev, detail=f"{key} at p = 0 from the noisy-simulator pipeline vs the exact solver"))
            # --- claim under test: V survives where the state fidelity has collapsed
            surv = _interp_loglin(lv, V / V[0], hF)
            checks.append(Check(name=f"V_survives_where_fidelity_halved[{score}/{kind}]", passed=bool(surv >= SURVIVAL_MIN), measured=surv,
                                threshold=SURVIVAL_MIN, comparison=">=", severity=sev,
                                detail=f"{key}/{key}0 = {surv:.3f} at p_half(F_final) = {hF:.3g} (F_mean there {_interp_loglin(lv, Fm, hF):.3f})"))
            # --- detection threshold diagnostic (informational): where V falls below 3 sigma for a shot budget
            curve0 = np.asarray(results["phi_exact"], dtype=float)
            parts = []
            for shots in REFERENCE_SHOTS:
                sig = _sigma_score(theta, curve0, shots, n_configs, score)
                below = np.where(V < 3 * sig)[0]  # first swept level where V(p) < 3 sigma
                p_det = float(lv[below[0]]) if len(below) else float("inf")
                parts.append(f"{shots} shots/circuit: sigma={sig:.4f}, V < 3 sigma from p = {p_det:.3g}")
            checks.append(Check(name=f"detection_threshold[{score}/{kind}]", passed=True, severity="warning", detail="; ".join(parts)))
            # --- original hypothesis, rejected by the data, kept as a record
            sV = initial_log_slope(lv, V / V[0])
            ratio = sV / sF if sF > 0 else float("inf")
            checks.append(Check(name=f"rejected_hypothesis_slope_ratio[{score}/{kind}]", passed=bool(ratio >= RATIO_MIN), measured=ratio, threshold=RATIO_MIN,
                                comparison=">=", severity="warning",
                                detail=f"original hypothesis (V decays faster than fidelity), rejected: s_{key}={sV:.3g}, s_F_final={sF:.3g}, s_F_mean={sFm:.3g}; p_half({key})={half_level(lv, V / V[0]):.3g}, p_half(F_final)={hF:.3g}, p_half(F_mean)={hFm:.3g}"))
            mono = bool(np.all(np.diff(V[: max(2, int(np.sum(V / V[0] > 0.2)))]) <= 1e-3))
            checks.append(Check(name=f"monotone_decay[{score}/{kind}]", passed=mono, severity="warning",
                                detail=f"{key} should not rise with noise while above 20 % of its clean value"))
    return checks
