"""Which static coherent error, repeated every Trotter step, looks like an inverted hardware run?

    python -m rpbench.hardware.coherent_fit [--run ibm_fez__minimal]

One Pauli term (X, Y, Z on any spin, or ZZ between S1 and another spin) is added to every Trotter step of the
noise-free circuits as a rotation by phi. The resulting yields, for every angle and nuclear configuration
separately, are compared with the measured ones up to one overall scale, after removing the mean level of each
configuration. A model has to reproduce the angular pattern of all four configurations as well as the sign of the
average curve.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from rpbench.circuits import engine
from rpbench.circuits.routes import RouteConfig, hamiltonian_terms
from rpbench.hardware.dataset import load_run
from rpbench.hardware.decode import quantities, yields
from rpbench.hardware.run_hardware import configs_for, params_for
from rpbench.results import RESULTS_ROOT

PHIS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def model_yields(params: Any, cfg: RouteConfig, thetas: np.ndarray, configs: list[int], term: dict[int, str], phi: float) -> np.ndarray:
    """Route-1 yields (theta, config) with exp(-i phi P / 2) appended to every Trotter step; `term` maps qubit -> Pauli."""
    n, dt, grid = params.n_spins, cfg.dt(params), cfg.grid()
    label = "".join(term.get(n - 1 - i, "I") for i in range(n))
    q = np.zeros((len(thetas), len(configs), len(grid)))
    for a, th in enumerate(thetas):
        psi = engine.initial_batch(params.n_nuclei, configs)
        q[a, :, 0] = engine.singlet_probability(psi, n)
        terms = hamiltonian_terms(params, float(th))
        for j in range(1, cfg.n_steps + 1):
            psi = engine.apply_trotter_step(psi, n, terms, dt, 1)
            if phi:
                psi = engine.apply_rotation(psi, n, label, phi)
            if j in grid:
                q[a, :, grid.index(j)] = engine.singlet_probability(psi, n)
    return yields("haberkorn", params, cfg.times(params), q)


def compare(data: np.ndarray, model: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    d, m = data - data.mean(axis=0), model - model.mean(axis=0)
    scale = float((d * m).sum() / (m * m).sum())
    return {"corr_all": float(np.corrcoef(d.ravel(), m.ravel())[0, 1]), "scale": scale, "rms_residual": float(np.sqrt(np.mean((d - scale * m) ** 2))),
            "corr_average_with_reference": float(np.corrcoef(model.mean(axis=1), reference.mean(axis=1))[0, 1])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="ibm_fez__minimal")
    a = ap.parse_args(argv)
    run = load_run(a.run); plan = run["plan"]
    params = params_for(plan); cfgs = configs_for(plan, params); cfg = RouteConfig.for_grid(plan["n_steps"], plan["grid_points"])
    degs = np.linspace(0.0, 180.0, plan["n_theta"]); thetas = np.deg2rad(degs)
    q, _ = quantities(run, list(degs), cfgs, cfg.grid(), min(float(f) for f in plan["folds"]))
    data = yields("haberkorn", params, cfg.times(params), q)
    ref = model_yields(params, cfg, thetas, cfgs, {}, 0.0)
    names = ["S1", "S2", *(n.name for n in params.nuclei)]
    terms = {f"{p} on {names[k]}": {k: p} for k in range(params.n_spins) for p in "XYZ"} | {f"ZZ on S1 and {names[k]}": {0: "Z", k: "Z"} for k in range(1, params.n_spins)}
    rows: list[dict[str, Any]] = [{"term": "none", "phi": 0.0, **compare(data, ref, ref)}]
    rows += [{"term": name, "phi": phi, **compare(data, model_yields(params, cfg, thetas, cfgs, t, phi), ref)} for name, t in terms.items() for phi in PHIS]
    rows.sort(key=lambda r: -r["corr_all"])
    spread = float(np.sqrt(np.mean((data - data.mean(axis=0)) ** 2)))
    out = {"run": a.run, "rms_of_data_about_configuration_means": spread, "measured_corr_average_with_reference": float(np.corrcoef(data.mean(axis=1), ref.mean(axis=1))[0, 1]), "models": rows}
    path = RESULTS_ROOT / "phase5" / "analysis" / f"coherent_fit_{a.run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{a.run}: rms of the data about the mean of each configuration {spread:.4f}; average curve vs reference {out['measured_corr_average_with_reference']:+.2f}")
    for r in rows[:8] + [r for r in rows if r["term"] == "none"]:
        print(f"{r['term']:>16} phi={r['phi']:.2f}  corr {r['corr_all']:+.3f}  residual {r['rms_residual']:.4f}  average curve {r['corr_average_with_reference']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
