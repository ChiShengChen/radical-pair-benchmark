"""Phase 2 verifier: the circuit routes converge to the Phase 1 exact solution.

    assert |V_trotter - V_exact| < EPS_V      for every route at the finest step
plus curve-level agreement, monotone convergence, circuit/engine equivalence and the
shot-based estimator agreeing with its infinite-shot value.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qiskit.quantum_info import Statevector

from rpbench.circuits import engine
from rpbench.circuits.routes import ROUTES, RouteConfig, route1_circuits
from rpbench.circuits.trotter import hamiltonian_terms
from rpbench.results import RESULTS_ROOT, Check
from rpbench.io_hdf5 import load_results
from rpbench.params import default_params

EPS_V = 5e-3          # absolute on V (V_exact = 0.069 for the benchmark model -> ~7 % relative)
EPS_CURVE = 5e-3      # max_theta |Phi_route - Phi_exact|
EPS_SHOTS_V = 0.03    # shot-based V vs its ideal value at the largest shot budget (warning)
PHASE2_H5 = RESULTS_ROOT / "phase2" / "phase2.h5"


def check_circuit_engine_equivalence() -> Check:
    p = default_params()
    cfg = RouteConfig(n_steps=4, measure_every=2)
    n = 2 + p.n_nuclei
    worst = 0.0
    for c in (0, 3):
        circs = route1_circuits(p, 1.3, cfg, c)
        psi = engine.initial_batch(p.n_nuclei, [c])
        terms = hamiltonian_terms(p, 1.3)
        probs = [engine.singlet_probability(psi, n)[0]]
        for j in range(1, cfg.n_steps + 1):
            psi = engine.apply_trotter_step(psi, n, terms, cfg.dt(p))
            if j in cfg.grid():
                probs.append(engine.singlet_probability(psi, n)[0])
        for qc, ref in zip(circs, probs):
            sv = np.asarray(Statevector(qc.remove_final_measurements(inplace=False)).data)
            p00 = float(np.sum(np.abs(sv[0::4]) ** 2))
            worst = max(worst, abs(p00 - ref))
    return Check(name="circuit_equals_engine", passed=worst < 1e-9, measured=worst, threshold=1e-9,
                 detail="Qiskit route-1 circuits reproduce the numpy engine's singlet probabilities")


def check_trotter_convergence(results: dict[str, Any] | None = None, path: Path = PHASE2_H5) -> list[Check]:
    checks = [check_circuit_engine_equivalence()]
    if results is None:
        if not path.exists():
            return checks + [Check(name="phase2_results_present", passed=False, detail=f"{path} missing: run circuits.run_phase2")]
        results = load_results(path)
    conv = results["convergence"]
    V_exact = float(results["V_exact"])
    n_steps = np.asarray(conv["n_steps"])
    for r in ROUTES:
        errV = np.abs(np.asarray(conv[r]["V"]) - V_exact)
        errC = np.asarray(conv[r]["max_abs_curve_error"])
        checks.append(Check(name=f"V_convergence[{r}]", passed=bool(errV[-1] < EPS_V), measured=float(errV[-1]), threshold=EPS_V,
                            detail=f"|V_trotter - V_exact| at n_steps={int(n_steps[-1])}"))
        checks.append(Check(name=f"curve_convergence[{r}]", passed=bool(errC[-1] < EPS_CURVE), measured=float(errC[-1]), threshold=EPS_CURVE,
                            detail=f"max_theta |Phi_route - Phi_exact| at n_steps={int(n_steps[-1])}"))
        mono = bool(errC[-1] <= errC[-2] <= errC[-3]) or bool(errC[-3:].max() < 1e-3)
        checks.append(Check(name=f"monotone_convergence[{r}]", passed=mono, measured=float(errC[-1] / max(errC[-3], 1e-16)), threshold=1.0,
                            detail="curve error non-increasing over the three finest step counts (or already < 1e-3)"))
    if "shots" in results:
        sh = results["shots"]
        for r in ROUTES:
            d = sh[r]
            i = int(np.argmax(np.asarray(d["shots"]) * 0 + np.asarray(d["n_steps"]) * 1e6 + np.asarray(d["shots"])))
            dev = abs(float(np.asarray(d["V"])[i]) - float(np.asarray(d["V_ideal_same_cfg"])[i]))
            checks.append(Check(name=f"shot_estimator_vs_ideal[{r}]", passed=dev < EPS_SHOTS_V, measured=dev, threshold=EPS_SHOTS_V,
                                severity="warning", detail=f"largest budget: n_steps={int(np.asarray(d['n_steps'])[i])}, shots={int(np.asarray(d['shots'])[i])}"))
    if "unequal_rates" in results:
        u = results["unequal_rates"]
        for r in ROUTES:
            b = float(u[r]["bias_V"])
            if r == "haberkorn":
                checks.append(Check(name="route1_bias_documented[k_S!=k_T]", passed=True, measured=b, threshold=EPS_V, severity="warning",
                                    detail="route 1 is a model approximation when k_S != k_T; bias recorded, not hidden"))
            else:
                checks.append(Check(name=f"unbiased_unequal_rates[{r}]", passed=b < EPS_V, measured=b, threshold=EPS_V,
                                    detail="routes 2/3 must converge for k_S != k_T"))
    return checks
