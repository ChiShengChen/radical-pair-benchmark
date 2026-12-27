"""Mirror asymmetry of the hardware yield curves, with the nuclear configurations paired correctly.

The mirror symmetry of the model is a pi rotation about x of *every* spin (U_x). It maps theta to pi - theta and
flips every nuclear basis state, so the exact relation per nuclear configuration c is

    Phi_c(theta) = Phi_cbar(pi - theta),      cbar = bitwise complement of c,

and Phi_c(theta) = Phi_c(pi - theta) holds only after averaging over configurations. Comparing a configuration
with itself is non-zero already for noise-free circuits (0.005 for 16 steps, 4 grid intervals) and responds to
errors that respect the symmetry.

    python -m rpbench.hardware.mirror_asymmetry --runs     # every stored run against its shot-noise null
    python -m rpbench.hardware.mirror_asymmetry --scan     # coherent-error check on the numpy engine
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from rpbench.circuits import engine
from rpbench.circuits.routes import RouteConfig, hamiltonian_terms, ideal_yield, route1_yield_from_grid
from rpbench.hardware.dataset import load_run, run_keys
from rpbench.hardware.decode import quantities, route_of, yields as grid_yields
from rpbench.hardware.run_hardware import configs_for, params_for
from rpbench.params import default_hamiltonian_path, load_params
from rpbench.results import RESULTS_ROOT

OUT = RESULTS_ROOT / "phase5" / "analysis" / "mirror_asymmetry.json"


def paired_antisymmetric(y: np.ndarray) -> np.ndarray:
    """(y_c(theta) - y_cbar(pi - theta)) / 2 for y of shape (n_theta, n_config, ...); theta grid symmetric."""
    return np.asarray((y - y[::-1, ::-1]) / 2)


def amplitude(phi: np.ndarray) -> float:
    """rms over theta of the antisymmetric part, averaged over configurations."""
    return float(np.sqrt(np.mean(paired_antisymmetric(phi) ** 2, axis=0)).mean())


def analyse(run: dict[str, Any], n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    plan = run["plan"]
    route = route_of(plan)
    cfg = RouteConfig.for_grid(plan["n_steps"], plan["grid_points"])
    params = params_for(plan)
    grid, times = cfg.grid(), cfg.times(params)
    thetas = np.linspace(0.0, 180.0, int(plan["n_theta"]))
    cfgs = configs_for(plan, params)
    if cfgs != list(range(2 ** params.n_nuclei)):
        raise ValueError("needs all nuclear configurations")
    q, _ = quantities(run, list(thetas), cfgs, grid, min(float(f) for f in plan["folds"]))
    shots = int(plan["shots"])

    def yields(x: np.ndarray) -> np.ndarray:
        return grid_yields(route, params, times, x)

    phi = yields(q)
    ideal = np.array([ideal_yield(route, params, np.deg2rad(th), cfg, cfgs) for th in thetas])
    sym = np.clip(q - paired_antisymmetric(q), 0.0, 1.0)
    null = np.array([amplitude(yields(rng.binomial(shots, sym) / shots)) for _ in range(n_boot)])
    a = amplitude(phi)
    return {"route": route, "A": a, "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "z": float((a - null.mean()) / null.std()),
            "corr": float(np.corrcoef(phi.mean(axis=1), ideal)[0, 1]), "n_theta": len(thetas), "n_boot": n_boot}


def scan(phis: tuple[float, ...] = (0.1, 0.3, 0.6)) -> list[dict[str, Any]]:
    """One coherent rotation per Trotter step on one electron qubit: does it break the symmetry, does it invert?"""
    params = load_params(default_hamiltonian_path())
    cfg = RouteConfig.for_grid(16, 4)
    n, dt, times, grid = 2 + params.n_nuclei, cfg.dt(params), cfg.times(params), cfg.grid()
    thetas = np.linspace(0.0, np.pi, 10)

    def curve(axis: str, q: int, phi: float) -> np.ndarray:
        label = ["I"] * n
        label[n - 1 - q] = axis
        out = np.zeros((len(thetas), 2 ** params.n_nuclei))
        for i, th in enumerate(thetas):
            psi = engine.initial_batch(params.n_nuclei, list(range(2 ** params.n_nuclei)))
            p = [engine.singlet_probability(psi, n)]
            for j in range(1, cfg.n_steps + 1):
                psi = engine.apply_trotter_step(psi, n, hamiltonian_terms(params, float(th)), dt, 1)
                psi = engine.apply_rotation(psi, n, "".join(label), phi)
                if j in grid:
                    p.append(engine.singlet_probability(psi, n))
            out[i] = [route1_yield_from_grid(params, times, c) for c in np.array(p).T]
        return out

    ref = curve("X", 0, 0.0)
    rows = [{"axis": "none", "electron": 0, "phi": 0.0, "A": amplitude(ref), "corr": 1.0}]
    for axis in "XYZ":
        for q in (0, 1):
            for phi in phis:
                y = curve(axis, q, phi)
                rows.append({"axis": axis, "electron": q + 1, "phi": phi, "A": amplitude(y),
                             "corr": float(np.corrcoef(y.mean(axis=1), ref.mean(axis=1))[0, 1])})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", action="store_true")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    out: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}
    if a.scan:
        out["coherent_scan"] = scan()
        for r in out["coherent_scan"]:
            print(f"{r['axis']:>4} S{r['electron']} phi={r['phi']:.1f}  A={r['A']:.4f}  corr={r['corr']:+.2f}")
    if a.runs:
        rng = np.random.default_rng(0)
        out["runs"] = {k: analyse(load_run(k), a.n_boot, rng) for k in run_keys()}
        for k, r in sorted(out["runs"].items(), key=lambda kv: -kv[1]["A"]):
            print(f"{k:<36} corr={r['corr']:+.2f} A={r['A']:.4f} null={r['null_mean']:.4f}+-{r['null_sd']:.4f} z={r['z']:.1f}")
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
