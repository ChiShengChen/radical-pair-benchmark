"""Look inside the stored hardware runs (offline).

    python -m rpbench.hardware.replay decompose                                    # per-configuration, per-time tables
    python -m rpbench.hardware.replay noise-model --model Fez --run ibm_fez__minimal
    python -m rpbench.hardware.replay noise-model --model ideal --run ibm_kingston__route3_raw

`noise-model` runs the exact submitted circuits on the noise model of a Qiskit fake backend (depolarising,
thermal relaxation, readout), or without noise for `ideal`.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from rpbench.circuits.routes import RouteConfig, ideal_yield
from rpbench.classical.exact_solver import singlet_yield
from rpbench.hardware.dataset import load_circuits, load_run, run_keys
from rpbench.hardware.decode import quantities, route_of, yields
from rpbench.hardware.run_hardware import configs_for, params_for
from rpbench.results import RESULTS_ROOT

A = RESULTS_ROOT / "phase5" / "analysis"


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def cmd_decompose(a: argparse.Namespace) -> int:
    lines = ["# Hardware runs, per nuclear configuration and per measurement time", "",
             "q(t_j) is the singlet probability (route 1) or the probability of a kept shot being a singlet (route 3), averaged over",
             "configurations. Correlations are with the exact curve over the angle.", ""]
    for key in run_keys():
        run = load_run(key); plan = run["plan"]; route = route_of(plan)
        cfg = RouteConfig.for_grid(plan["n_steps"], plan["grid_points"])
        params = params_for(plan); cfgs = configs_for(plan, params); grid = cfg.grid()
        thetas = np.linspace(0.0, 180.0, plan["n_theta"])
        f0 = min(float(f) for f in plan["folds"])
        q, kept = quantities(run, list(thetas), cfgs, grid, f0)
        phi = yields(route, params, cfg.times(params), q)
        exact = np.array([singlet_yield(params, float(np.deg2rad(t))).phi_S for t in thetas])
        deepest = [r for r in run["circuits"] if r["grid_index"] == grid[-1] and abs(float(r["fold"]) - f0) < 1e-9]
        lines += [f"## {key} (route {route}, {plan['n_steps']} steps)", "",
                  f"- correlation per nuclear configuration: {[round(_corr(phi[:, c], exact), 2) for c in range(len(cfgs))]}",
                  f"- correlation per time t_j, j > 0: {[round(_corr(q[:, :, g].mean(axis=1), exact), 2) for g in range(1, len(grid))]}",
                  f"- largest |Phi_c(theta) - Phi_c(180 - theta)| per configuration: {[round(float(np.max(np.abs(phi[:, c] - phi[::-1, c]))), 3) for c in range(len(cfgs))]}",
                  f"- q at t_0, preparation and readout only (ideal 1): {q[:, :, 0].mean():.3f}",
                  f"- kept fraction per time: {np.round(kept.mean(axis=(0, 1)), 4).tolist()}",
                  f"- deepest circuit: {min(r['cz'] for r in deepest)}-{max(r['cz'] for r in deepest)} CZ, depth {max(r['depth'] for r in deepest)}", "",
                  "| theta | " + " | ".join(f"q(t_{j})" for j in grid) + " | yield | exact |", "|---|" + "---|" * (len(grid) + 2)]
        for i, th in enumerate(thetas):
            lines.append(f"| {th:.0f} | " + " | ".join(f"{q[i, :, g].mean():.3f}" for g in range(len(grid))) + f" | {phi[i].mean():.3f} | {exact[i]:.3f} |")
        lines.append("")
    A.mkdir(parents=True, exist_ok=True)
    (A / "decomposition.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


def cmd_noise_model(a: argparse.Namespace) -> int:
    from qiskit_aer import AerSimulator
    run = load_run(a.run); plan = run["plan"]; route = route_of(plan)
    params = params_for(plan); cfgs = configs_for(plan, params)
    cfg = RouteConfig.for_grid(plan["n_steps"], plan["grid_points"])
    thetas = np.linspace(0.0, 180.0, plan["n_theta"])
    f0 = min(float(f) for f in plan["folds"])
    sel = [(r, qc) for r, qc in zip(run["circuits"], load_circuits(a.run), strict=True) if abs(float(r["fold"]) - f0) < 1e-9]
    if a.model.lower() == "ideal":
        sim = AerSimulator(seed_simulator=0)
    else:
        from rpbench.mitigation.noise_models import fake_backend
        sim = AerSimulator.from_backend(fake_backend(a.model), seed_simulator=0)
    res = sim.run([qc for _, qc in sel], shots=int(plan["shots"])).result()
    replayed = {**run, "circuits": [{**r, "counts": res.get_counts(i)} for i, (r, _) in enumerate(sel)]}
    q, _ = quantities(replayed, list(thetas), cfgs, cfg.grid(), f0)
    phi = yields(route, params, cfg.times(params), q).mean(axis=1)
    exact = np.array([singlet_yield(params, float(np.deg2rad(t))).phi_S for t in thetas])
    ideal = np.array([ideal_yield(route, params, float(np.deg2rad(t)), cfg, cfgs) for t in thetas])
    out = {"model": a.model, "run": a.run, "route": route, "theta_deg": thetas.tolist(), "phi_model": phi.tolist(), "exact": exact.tolist(),
           "ideal": ideal.tolist(), "shape_corr": _corr(phi, exact), "shape_corr_vs_ideal": _corr(phi, ideal),
           "max_abs_dev_from_ideal": float(np.max(np.abs(phi - ideal))), "level": float(phi.mean())}
    if a.write:
        A.mkdir(parents=True, exist_ok=True)
        (A / f"replay_{a.model}_{a.run}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"{a.run} on {a.model}: level {out['level']:.3f}, shape correlation {out['shape_corr_vs_ideal']:+.3f} with the reference, {out['shape_corr']:+.3f} with the exact curve")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("decompose")
    r = sub.add_parser("noise-model"); r.add_argument("--model", default="Fez", help="fake backend name, or 'ideal'"); r.add_argument("--run", default="ibm_fez__minimal")
    r.add_argument("--write", action="store_true", help="store the result under results/phase5/analysis/")
    a = ap.parse_args(argv)
    return {"decompose": cmd_decompose, "noise-model": cmd_noise_model}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
