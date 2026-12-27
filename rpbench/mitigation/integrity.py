"""Phase 4 verifier: error mitigation must bring V closer to its Trotter-limited ideal.

For every (device model, route, method) the mitigated |V - V_ideal| must be smaller than
the raw one, and the improvement must be statistically clear: the error reduction must
exceed twice its standard error, sigma = sqrt(sd(V_raw)^2 + sd(V_mit)^2) with both standard
deviations from bootstrap (binomial resampling for raw/ZNE, disjoint sample subsets for PEC). A mitigation that does not improve V
means either a pipeline bug or a regime where the method cannot work (PEC overhead); the
depth at which each method was run is recorded so the two are distinguishable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import selected_score, visibility_fit
from rpbench.results import RESULTS_ROOT, Check
from rpbench.io_hdf5 import load_results

PHASE4_H5 = RESULTS_ROOT / "phase4" / "phase4.h5"


def _robust_sd(x: np.ndarray) -> float:
    """IQR-based standard deviation: PEC bootstrap resamples occasionally produce unphysical curves
    (near-zero mean -> huge V) that would dominate a plain standard deviation."""
    x = x[np.isfinite(x) & (x >= 0) & (x < 2.0)]  # V of a physical yield curve; drop unphysical resamples
    if len(x) < 4:
        return float(np.std(x)) if len(x) else float("nan")
    q1, q3 = np.percentile(x, [25, 75])
    return float((q3 - q1) / 1.349)


def check_mitigation_improves_v(results: dict[str, Any] | None = None, path: Path = PHASE4_H5) -> list[Check]:
    if results is None:
        if not path.exists():
            return [Check(name="phase4_results_present", passed=False, detail=f"{path} missing: run benchmarks.run_phase4")]
        results = load_results(path)
    checks: list[Check] = []
    theta = np.deg2rad(np.asarray(results["theta_deg"], dtype=float))
    sel = selected_score()
    for dev, dres in results["devices"].items():
        for route, rres in dres["routes"].items():
            for method in ("zne", "pec"):
                if method not in rres:
                    checks.append(Check(name=f"{method}_present[{dev}/{route}]", passed=False, detail="method not run"))
                    continue
                m = rres[method]
                raw_curve = np.asarray(m["phi_per_scale"])[0] if method == "zne" else np.asarray(m["phi_raw"])
                mit_curve = np.asarray(m["phi_mitigated"])
                n_steps = int(m["n_steps"])
                for score in ("range", "fit"):
                    sev: Literal["blocker", "warning"] = "blocker" if score == sel else "warning"
                    if score == "range":
                        V_ideal, V_raw, V_mit = float(m["V_ideal_same_cfg"]), float(m["V_raw"]), float(m["V_mitigated"])
                        b_raw, b_mit = m["boot_V_raw"], m["boot_V_mitigated"]
                    else:
                        if "phi_ideal" not in m:
                            continue
                        V_ideal = visibility_fit(theta, np.asarray(m["phi_ideal"]))
                        V_raw, V_mit = visibility_fit(theta, raw_curve), visibility_fit(theta, mit_curve)
                        b_raw, b_mit = m.get("boot_Vfit_raw"), m.get("boot_Vfit_mitigated")
                    err_raw, err_mit = abs(V_raw - V_ideal), abs(V_mit - V_ideal)
                    checks.append(Check(name=f"{method}_improves[{score}/{dev}/{route}]", passed=bool(err_mit < err_raw), measured=err_mit,
                                        threshold=err_raw, severity=sev,
                                        detail=f"n_steps={n_steps}: |raw - ideal|={err_raw:.4f} -> |{method} - ideal|={err_mit:.4f} (ideal {V_ideal:.4f})"))
                    if b_raw is None or b_mit is None:
                        continue
                    sd_raw = _robust_sd(np.asarray(b_raw, dtype=float))
                    sd_mit = _robust_sd(np.asarray(b_mit, dtype=float))
                    sigma = float(np.hypot(sd_raw, sd_mit))
                    z = (err_raw - err_mit) / sigma if np.isfinite(sigma) and sigma > 0 else float("nan")
                    checks.append(Check(name=f"{method}_improvement_significant[{score}/{dev}/{route}]", passed=bool(np.isfinite(z) and z > 2.0),
                                        measured=float(z) if np.isfinite(z) else None, threshold=2.0, comparison=">", severity=sev,
                                        detail=(f"z = reduction/sigma, sigma={sigma:.4f} (sd raw {sd_raw:.4f}, sd {method} {sd_mit:.4f})" if np.isfinite(sigma)
                                                else f"spread not estimable: every {method} bootstrap resample was unphysical (gamma^N too large for the sample budget)")))
    return checks
