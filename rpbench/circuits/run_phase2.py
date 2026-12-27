"""Phase 2 runner: Trotter convergence of the three recombination routes (Fig 2 data),
resource-vs-accuracy at finite shots (Fig 3 data), verifier and result pack.

    python -m rpbench.circuits.run_phase2 [--quick]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from rpbench.circuits.integrity import check_trotter_convergence
from rpbench.circuits.routes import ROUTES, RouteConfig, ideal_curve, ideal_yield
from rpbench.circuits.simulate import Backend, route_resources, run_route
from rpbench.classical.exact_solver import phi_curve, singlet_yield
from rpbench.results import RESULTS_ROOT, ResultPack, RunPlan, VerifierResult
from rpbench.io_hdf5 import save_results
from rpbench.params import HAMILTONIAN_DIR, load_params, default_hamiltonian_path


def visibility(c: np.ndarray) -> float:
    return float((c.max() - c.min()) / c.mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamiltonian", default=str(default_hamiltonian_path()))
    ap.add_argument("--quick", action="store_true", help="small sweep for smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    params = load_params(a.hamiltonian)

    conv_steps = [8, 16, 32, 64, 128] if a.quick else [8, 12, 16, 24, 32, 48, 64, 128, 256]
    fig3_steps = [8, 16] if a.quick else [8, 16, 32]
    fig3_shots = [200, 1000] if a.quick else [200, 1000, 4000]
    fig3_thetas = np.deg2rad(np.linspace(0, 180, 7))
    grid_points = 12

    plan = RunPlan(phase=2, title="Circuit encoding and three recombination routes", hamiltonian=Path(a.hamiltonian).name,
                     seeds=[a.seed],
                     inputs={"convergence_n_steps": conv_steps, "T_max_lifetimes": 8.0, "fig3_n_steps": fig3_steps,
                             "fig3_shots_per_circuit": fig3_shots, "fig3_theta_deg": np.rad2deg(fig3_thetas).tolist(),
                             "fig3_grid_points": grid_points, "routes": list(ROUTES)})
    pack = ResultPack(plan=plan)
    pack.log("start")

    exact = phi_curve(params)
    V_exact = visibility(exact)
    exact7 = np.array([singlet_yield(params, float(t)).phi_S for t in fig3_thetas])
    V_exact7 = visibility(exact7)

    # ---- Fig 2: ideal (infinite-shot) convergence ------------------------------------
    conv: dict[str, object] = {"n_steps": np.array(conv_steps), "orders": np.array([1, 2])}
    for r in ROUTES:
        for order in (1, 2):
            Vs, errs, twoq, curves = [], [], [], []
            for n in conv_steps:
                cfg = RouteConfig(n_steps=n, order=order)
                c = ideal_curve(r, params, cfg)
                curves.append(c)
                Vs.append(visibility(c))
                errs.append(float(np.max(np.abs(c - exact))))
                twoq.append(route_resources(r, params, RouteConfig.for_grid(n, grid_points, order=order))["two_qubit_gates_per_theta"])
                pack.log("convergence", route=r, order=order, n_steps=n, V=Vs[-1], err=errs[-1])
            rec = {"V": np.array(Vs), "max_abs_curve_error": np.array(errs), "two_qubit_gates_per_theta": np.array(twoq), "curves": np.array(curves)}
            if order == 1:
                conv[r] = rec  # first-order series is the gate's subject (unchanged layout for the verifier)
            else:
                conv[f"{r}_order2"] = rec
    print("convergence done", {r: float(np.abs(conv[r]["V"][-1] - V_exact)) for r in ROUTES})  # type: ignore[index,call-overload]

    # ---- unequal rates: route 1 is an approximation, routes 2/3 are not -----------------
    pu = params.model_copy(update={"recombination": params.recombination.model_copy(update={"k_T_per_us": 3 * params.k_S})})
    exact_u = phi_curve(pu)
    uneq: dict[str, object] = {"k_T_over_k_S": 3.0, "V_exact": visibility(exact_u)}
    for r in ROUTES:
        c = ideal_curve(r, pu, RouteConfig(n_steps=conv_steps[-1]))
        uneq[r] = {"V": visibility(c), "bias_V": abs(visibility(c) - visibility(exact_u)), "max_abs_curve_error": float(np.max(np.abs(c - exact_u)))}
    print("unequal rates", {r: uneq[r]["bias_V"] for r in ROUTES})  # type: ignore[index,call-overload]

    # ---- Fig 3: resources vs accuracy at finite shots (noiseless sampling) --------------
    shots_data: dict[str, object] = {"theta_deg": np.rad2deg(fig3_thetas), "V_exact_7pt": V_exact7, "phi_exact_7pt": exact7}
    for r in ROUTES:
        rows: dict[str, list[float]] = {k: [] for k in ("n_steps", "shots", "V", "V_ideal_same_cfg", "abs_err_V", "abs_err_V_ideal",
                                                        "total_two_qubit_gates", "shot_weighted_two_qubit_gates", "n_circuits", "max_depth", "seconds")}
        for n in fig3_steps:
            cfg = RouteConfig.for_grid(n, grid_points)
            ideal = visibility(np.array([ideal_yield(r, params, float(t), cfg) for t in fig3_thetas]))
            for s in fig3_shots:
                t0 = time.perf_counter()
                run = run_route(r, params, cfg, shots=s, backend=Backend(seed=a.seed), thetas=fig3_thetas)
                V = visibility(run.phi)
                for k, v in (("n_steps", n), ("shots", s), ("V", V), ("V_ideal_same_cfg", ideal), ("abs_err_V", abs(V - V_exact7)),
                             ("abs_err_V_ideal", abs(ideal - V_exact7)), ("total_two_qubit_gates", run.total_two_qubit_gates),
                             ("shot_weighted_two_qubit_gates", run.shot_weighted_two_qubit_gates), ("n_circuits", run.n_circuits),
                             ("max_depth", run.max_depth), ("seconds", time.perf_counter() - t0)):
                    rows[k].append(float(v))
                pack.log("fig3", route=r, n_steps=n, shots=s, V=V, seconds=rows["seconds"][-1])
                print(f"fig3 {r:15s} n={n:4d} shots={s:5d} V={V:.4f} (ideal {ideal:.4f}, exact {V_exact7:.4f}) {rows['seconds'][-1]:.1f}s", flush=True)
        shots_data[r] = {k: np.array(v) for k, v in rows.items()}

    h5 = save_results(RESULTS_ROOT / "phase2" / "phase2.h5", params, {
        "theta_deg": params.field.theta.values_deg(), "phi_exact": exact, "V_exact": V_exact,
        "convergence": conv, "unequal_rates": uneq, "shots": shots_data,
        "resources_per_route": {r: route_resources(r, params, RouteConfig.for_grid(100, grid_points)) for r in ROUTES},
    })
    pack.add_artifact("phase2_h5", h5)
    from rpbench.io_hdf5 import load_results
    checks = check_trotter_convergence(load_results(h5))
    pack.verifier = VerifierResult(phase=2, checks=checks)
    pack.metrics = {"V_exact": V_exact, **{f"V_err_finest[{r}]": float(abs(conv[r]["V"][-1] - V_exact)) for r in ROUTES},  # type: ignore[index,call-overload]
                    **{f"route1_bias_unequal_rates": uneq["haberkorn"]["bias_V"]}}  # type: ignore[index,call-overload]
    out = pack.write()
    pack.log("done", passed=pack.verifier.passed)
    print(pack.verifier.render())
    print(f"results: {out}")
    return 0 if pack.verifier.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
