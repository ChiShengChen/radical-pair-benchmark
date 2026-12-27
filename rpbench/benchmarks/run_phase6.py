"""Phase 6: scaling study, 4 -> 8 -> 12 qubits (2 -> 6 -> 10 nuclear spins).

For every scale the Phase 2 Trotter-convergence gate is re-run (three routes against the
exact solution on the *same* nuclear configurations), gate counts and depths are recorded,
and the exact solver is timed to estimate where classical simulation stops being cheap.

    python -m rpbench.benchmarks.run_phase6 [--quick]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import visibility
from rpbench.circuits.encoding import nuclear_configs
from rpbench.circuits.integrity import EPS_CURVE, EPS_V
from rpbench.circuits.routes import ROUTES, RouteConfig, ideal_yield, route_circuits
from rpbench.circuits.trotter import resources
from rpbench.classical.exact_solver import singlet_yield, singlet_yield_pure_states
from rpbench.results import RESULTS_ROOT, Check, ResultPack, RunPlan, VerifierResult
from rpbench.io_hdf5 import save_results
from rpbench.params import HAMILTONIAN_DIR, NucleusSpec, RadicalPairParams, load_params, default_hamiltonian_path

SCALES = (2, 6, 10)  # nuclear spins -> 4, 8, 12 qubits


def scaled_params(base: RadicalPairParams, n_nuclei: int) -> RadicalPairParams:
    """Generated model with extra nuclei: alternating anisotropic and isotropic tensors with
    geometrically decreasing couplings, all on S1. Not a molecule."""
    nuclei = list(base.nuclei)
    k = len(nuclei)
    while len(nuclei) < n_nuclei:
        i = len(nuclei) - k
        scale = 0.6 ** (i // 2 + 1)
        if i % 2 == 0:
            A = (-0.1 * scale, -0.1 * scale, 1.0 * scale)
        else:
            A = (0.3 * scale,) * 3
        nuclei.append(NucleusSpec(name=f"N_{len(nuclei)}", electron=0, A_mT=A, source="generated for the scaling study"))
    return base.with_nuclei(nuclei[:n_nuclei], name=f"{base.name}_q{2 + n_nuclei}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamiltonian", default=str(default_hamiltonian_path()))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sample-configs", type=int, default=64, help="nuclear configs sampled for >= 12 qubits")
    ap.add_argument("--n-theta-large", type=int, default=7, help="theta points for >= 12 qubits")
    ap.add_argument("--time-budget-hours", type=float, default=24.0)
    a = ap.parse_args(argv)
    base = load_params(a.hamiltonian)
    scales = SCALES if not a.quick else (2, 4)
    steps = [50, 100, 200] if not a.quick else [25, 50]
    plan = RunPlan(phase=6, title="Scaling study 4 -> 8 -> 12 qubits", hamiltonian=Path(a.hamiltonian).name,
                     inputs={"nuclear_spins": list(scales), "convergence_n_steps": steps, "sample_configs_large": a.sample_configs,
                             "n_theta_large": a.n_theta_large, "time_budget_hours": a.time_budget_hours})
    pack = ResultPack(plan=plan)
    checks: list[Check] = []
    n_qubits, exact_sec, mem_bytes = [], [], []
    conv: dict[str, dict] = {}
    res_tab: dict[str, dict[str, list[float]]] = {r: {"two_qubit_gates_per_circuit": [], "depth": [], "n_qubits": []} for r in ROUTES}
    for m in scales:
        p = scaled_params(base, m)
        nq = p.n_spins
        large = nq >= 12
        thetas = p.thetas if not large else np.deg2rad(np.linspace(0, 180, a.n_theta_large))
        cfgs = nuclear_configs(m, sample=a.sample_configs if large else None, seed=0)
        t0 = time.perf_counter()
        exact_full = np.array([singlet_yield(p, float(t), "sylvester" if not large else "eig").phi_S for t in thetas])
        sec = (time.perf_counter() - t0) / len(thetas)
        exact_cfg = exact_full if not large and len(cfgs) == 2**m else np.array([singlet_yield_pure_states(p, float(t), cfgs).mean() for t in thetas])
        pack.log("exact", n_qubits=nq, seconds_per_theta=sec, V_full=visibility(exact_full), V_sampled=visibility(exact_cfg), n_configs=len(cfgs))
        print(f"{nq} qubits: exact {sec:.1f}s/theta, V_exact={visibility(exact_full):.4f} (sampled configs: {visibility(exact_cfg):.4f})", flush=True)
        n_qubits.append(nq); exact_sec.append(sec); mem_bytes.append(16 * 4**nq)
        conv[str(nq)] = {"n_steps": np.array(steps), "theta_deg": np.rad2deg(thetas), "phi_exact": exact_full, "phi_exact_sampled": exact_cfg,
                         "n_configs": len(cfgs), "V_exact": visibility(exact_full), "V_exact_sampled": visibility(exact_cfg)}
        for r in ROUTES:
            Vs, errs = [], []
            for n in steps:
                t1 = time.perf_counter()
                c = np.array([ideal_yield(r, p, float(t), RouteConfig(n_steps=n), cfgs) for t in thetas])
                Vs.append(visibility(c)); errs.append(float(np.max(np.abs(c - exact_cfg))))
                pack.log("convergence", n_qubits=nq, route=r, n_steps=n, V=Vs[-1], err=errs[-1], seconds=time.perf_counter() - t1)
                print(f"   {r:15s} n={n:4d} V={Vs[-1]:.4f} err={errs[-1]:.2e} ({time.perf_counter() - t1:.0f}s)", flush=True)
            conv[str(nq)][r] = {"V": np.array(Vs), "max_abs_curve_error": np.array(errs)}
            eV = abs(Vs[-1] - visibility(exact_cfg))
            checks.append(Check(name=f"V_convergence[{nq}q/{r}]", passed=eV < EPS_V, measured=eV, threshold=EPS_V,
                                detail=f"|V_trotter - V_exact| at n_steps={steps[-1]} on {len(cfgs)} nuclear configs"))
            checks.append(Check(name=f"curve_convergence[{nq}q/{r}]", passed=errs[-1] < EPS_CURVE, measured=errs[-1], threshold=EPS_CURVE,
                                detail="max_theta curve error at the finest step"))
            circ = route_circuits(r, p, float(thetas[0]), RouteConfig.for_grid(steps[-1], 8), cfgs[0])
            rr = [resources(q) for q in circ]
            res_tab[r]["two_qubit_gates_per_circuit"].append(max(x["two_qubit_gates"] for x in rr))
            res_tab[r]["depth"].append(max(x["depth"] for x in rr))
            res_tab[r]["n_qubits"].append(rr[0]["n_qubits"])
    # classical crossover: fit log t = a + b n  (dense Sylvester is O(8^n) -> b ~ ln 8 asymptotically)
    q = np.array(n_qubits, dtype=float); lt = np.log(np.array(exact_sec))
    b, a0 = np.polyfit(q, lt, 1)
    budget = a.time_budget_hours * 3600
    cross_t = (np.log(budget) - a0) / b
    mem_limit = 120e9
    cross_m = np.log(mem_limit / 16) / np.log(4)
    classical = {"n_qubits": np.array(n_qubits), "exact_seconds_per_theta": np.array(exact_sec), "memory_bytes_dense": np.array(mem_bytes),
                 "log_fit_slope": float(b), "log_fit_intercept": float(a0), "time_budget_seconds": budget,
                 "crossover_qubits_time": float(cross_t), "crossover_qubits_memory_120GB": float(cross_m),
                 "asymptotic_slope_ln8": float(np.log(8))}
    checks.append(Check(name="scaling_fit_is_exponential", passed=bool(b > 0.5), measured=float(b), threshold=0.5, comparison=">",
                        severity="warning", detail="log-time slope per qubit (dense O(8^n) would give ln 8 = 2.08 asymptotically)"))
    h5 = save_results(RESULTS_ROOT / "phase6" / "phase6.h5", base, {"n_qubits": np.array(n_qubits), "convergence": conv,
                                                                       "resources": res_tab, "classical": classical})
    pack.add_artifact("phase6_h5", h5)
    pack.verifier = VerifierResult(phase=6, checks=checks)
    pack.metrics = {"classical": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in classical.items()},
                    "resources": res_tab}
    pack.notes.append("Extra nuclei are generated by scaled_params(); they do not describe a molecule.")
    out = pack.write()
    pack.log("done", passed=pack.verifier.passed)
    print(pack.verifier.render())
    print(f"results: {out}")
    return 0 if pack.verifier.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
