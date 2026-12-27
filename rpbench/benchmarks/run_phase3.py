"""Phase 3 runner: V vs fidelity under injected noise, checks, result pack.

    python -m rpbench.benchmarks.run_phase3 [--quick]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import visibility
from rpbench.benchmarks.integrity import check_v_survives_fidelity_loss
from rpbench.benchmarks.sensitivity import DEFAULT_LEVELS, NOISE_KINDS, sensitivity_sweep
from rpbench.circuits.routes import RouteConfig
from rpbench.classical.exact_solver import phi_curve
from rpbench.results import RESULTS_ROOT, ResultPack, RunPlan, VerifierResult
from rpbench.io_hdf5 import load_results, save_results
from rpbench.params import HAMILTONIAN_DIR, load_params, default_hamiltonian_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamiltonian", default=str(default_hamiltonian_path()))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-steps", type=int, default=100)
    ap.add_argument("--grid-points", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    params = load_params(a.hamiltonian)
    levels = (0.0, 1e-4, 1e-3, 1e-2) if a.quick else DEFAULT_LEVELS
    cfg = RouteConfig.for_grid(a.n_steps, a.grid_points)
    plan = RunPlan(phase=3, title="Benchmark score V and noise-sensitivity analysis", hamiltonian=Path(a.hamiltonian).name,
                     seeds=[a.seed],
                     inputs={"route": "haberkorn (unitary circuits, density-matrix simulation)", "n_steps": cfg.n_steps,
                             "measure_every": cfg.measure_every, "noise_levels": list(levels), "noise_kinds": list(NOISE_KINDS),
                             "one_qubit_error_fraction": 0.1})
    pack = ResultPack(plan=plan)
    pack.log("start")
    exact = phi_curve(params)
    from rpbench.benchmarks.anisotropy_visibility import selected_score, visibility_fit
    data: dict[str, object] = {"theta_deg": params.field.theta.values_deg(), "phi_exact": exact, "V_exact": visibility(exact),
                               "V_fit_exact": visibility_fit(params.thetas, exact), "selected_score": selected_score()}
    doc_res: dict[str, dict] = {}
    for kind in NOISE_KINDS:
        r = sensitivity_sweep(params, cfg, kind, levels, exact_curve=exact, seed=a.seed, log=pack.log)
        print(kind, "V/V0", np.round(r.V / r.V[0], 3), "F_mean", np.round(r.F_mean, 3), "F_final", np.round(r.F_final, 3), flush=True)
        sl, hl = r.slopes(), r.half_levels()
        data[kind] = {"levels": r.levels, "V": r.V, "V_fit": r.V_fit, "F_mean": r.F_mean, "F_final": r.F_final, "yield_abs_err": r.yield_abs_err,
                      "phi_curves": r.phi_curves, "slopes": sl, "half_levels": {k: (v if np.isfinite(v) else -1.0) for k, v in hl.items()}}
        doc_res[kind] = {"levels": r.levels, "V": r.V, "V_fit": r.V_fit, "F_mean": r.F_mean, "F_final": r.F_final, "slopes": sl, "half": hl}
    h5 = save_results(RESULTS_ROOT / "phase3" / "phase3.h5", params, data)
    pack.add_artifact("phase3_h5", h5)
    checks = check_v_survives_fidelity_loss(load_results(h5))
    pack.verifier = VerifierResult(phase=3, checks=checks)
    pack.metrics = {"V_exact": visibility(exact), **{f"{k}_slopes": v["slopes"] for k, v in doc_res.items()},
                    **{f"{k}_half_levels": {kk: (vv if np.isfinite(vv) else None) for kk, vv in v["half"].items()} for k, v in doc_res.items()}}
    out = pack.write()
    pack.log("done", passed=pack.verifier.passed)
    print(pack.verifier.render())
    print(f"results: {out}")
    return 0 if pack.verifier.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
