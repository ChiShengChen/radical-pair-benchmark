"""Phase 1 runner: exact ground truth Phi_S(theta), checks, result pack.

    python -m rpbench.classical.run_phase1 [--hamiltonian hamiltonians/minimal_4q.yaml]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rpbench.classical.exact_solver import sweep, unnormalised_singlet_trace
from rpbench.classical.integrity import check_rp_exact_solution
from rpbench.classical.spin_ops import pauli_terms
from rpbench.results import RESULTS_ROOT, ResultPack, RunPlan, VerifierResult
from rpbench.io_hdf5 import save_results
from rpbench.params import HAMILTONIAN_DIR, RadicalPairParams, load_params, default_hamiltonian_path


def visibility(curve: np.ndarray) -> float:
    return float((curve.max() - curve.min()) / curve.mean())


def trotter_depth_estimate(params: RadicalPairParams, rel_err: float = 1e-2) -> dict[str, float]:
    """Order-of-magnitude first-order Trotter requirement: dt ~ rel_err / (T * sum_terms|c|)
    with T = 6 lifetimes. Reported, not used as a check."""
    T = 6.0 / params.k_mean
    total = sum(abs(c) for _, c in pauli_terms(params, 0.7))
    dt = rel_err / (T * total) * 10  # empirical fudge: commutator norm << sum of |c|
    n_steps = int(np.ceil(T / dt))
    two_q_per_step = sum(1 for lbl, _ in pauli_terms(params, 0.7) if len(lbl.replace("I", "")) == 2)
    return {"T_max_us": T, "dt_us": dt, "n_steps": n_steps, "two_qubit_gates_per_step": two_q_per_step,
            "two_qubit_gates_full_time": n_steps * two_q_per_step}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamiltonian", default=str(default_hamiltonian_path()))
    ap.add_argument("--alt", default=str(HAMILTONIAN_DIR / "geomagnetic_4q.yaml"))
    a = ap.parse_args(argv)
    params = load_params(a.hamiltonian)
    plan = RunPlan(phase=1, title="Physics model and exact ground truth", hamiltonian=Path(a.hamiltonian).name,
                     inputs={"theta_deg": params.field.theta.values_deg().tolist(), "methods": ["liouville", "sylvester", "mesolve"]})
    pack = ResultPack(plan=plan)
    pack.log("start")

    res_l = sweep(params, "liouville")
    res_s = sweep(params, "sylvester")
    curve = np.array([r.phi_S for r in res_l])
    times = np.linspace(0.0, 6.0 / params.k_mean, 601)
    traces = {}
    for th in params.thetas[:: max(1, len(params.thetas) // 6)]:
        pS, norm = unnormalised_singlet_trace(params, float(th), times)
        traces[f"theta_{np.rad2deg(th):.1f}"] = {"pS_unnormalised": pS, "survival": norm}
    pack.log("sweep_done", V=visibility(curve))

    alt_params = load_params(a.alt) if a.alt else None
    alt_curve = np.array([r.phi_S for r in sweep(alt_params)]) if alt_params else None

    h5 = save_results(RESULTS_ROOT / "phase1" / "exact_yield.h5", params, {
        "theta_deg": params.field.theta.values_deg(), "theta_rad": params.thetas,
        "phi_S_liouville": curve, "phi_T_liouville": np.array([r.phi_T for r in res_l]),
        "phi_S_sylvester": np.array([r.phi_S for r in res_s]),
        "solver_seconds_liouville": np.array([r.seconds for r in res_l]),
        "solver_seconds_sylvester": np.array([r.seconds for r in res_s]),
        "V_exact": visibility(curve), "times_us": times, "traces": traces,
        **({"alt": {"name": alt_params.name, "theta_deg": alt_params.field.theta.values_deg(), "phi_S": alt_curve, "V": visibility(alt_curve)}}
           if alt_params is not None and alt_curve is not None else {}),
    })
    pack.add_artifact("exact_yield_h5", h5)

    checks = check_rp_exact_solution(params)
    pack.verifier = VerifierResult(phase=1, checks=checks)
    pack.metrics = {"V_exact": visibility(curve), "phi_S_min": float(curve.min()), "phi_S_max": float(curve.max()),
                    "phi_S_mean": float(curve.mean()), "trotter_estimate": trotter_depth_estimate(params),
                    **({"V_exact_alt": visibility(alt_curve)} if alt_curve is not None else {})}
    out = pack.write()
    pack.log("done", passed=pack.verifier.passed)
    print(pack.verifier.render())
    print(f"results: {out}")
    return 0 if pack.verifier.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
