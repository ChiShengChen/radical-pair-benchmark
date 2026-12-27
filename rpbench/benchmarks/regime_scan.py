"""Regime feasibility scan: how the benchmark parameters were chosen.

Which *regime* (hyperfine oscillations per lifetime, Zeeman-to-hyperfine ratio) gives a measurable
anisotropy and converges within a hardware-feasible number of Trotter steps?
The scan keeps the model topology and tensors of the base YAML and rescales

    k_S = k_T = k   (lifetime 1/k)        x = A_zz / k   hyperfine oscillations per lifetime (/2pi)
    B                                      y = omega / A_zz

For every (x, y) it records V_exact, the smallest n_steps (order 1 and 2, routes 1 and 2) with
|V_n - V_exact| < EPS_V and max_theta curve error < EPS_CURVE, and the two-qubit gate count
of the deepest circuit at that n.

    python -m rpbench.benchmarks.regime_scan            # writes results/regime_scan/regime_scan.{h5,md}
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import visibility
from rpbench.circuits.integrity import EPS_CURVE, EPS_V
from rpbench.circuits.routes import Route, RouteConfig, ideal_curve
from rpbench.circuits.simulate import route_resources
from rpbench.classical.exact_solver import phi_curve
from rpbench.results import RESULTS_ROOT
from rpbench.io_hdf5 import save_results
from rpbench.params import HAMILTONIAN_DIR, RadicalPairParams, load_params, default_hamiltonian_path

N_GRID = (8, 12, 16, 24, 32, 48, 64, 96, 128)


def rescaled(base: RadicalPairParams, x: float, y: float) -> RadicalPairParams:
    A_zz = max(abs(a) for n in base.nuclei for a in n.A_mT) * base.gamma_e   # rad/us
    k = A_zz / x
    B = y * A_zz / base.gamma_e
    d = base.model_dump()
    d["recombination"] = {"k_S_per_us": k, "k_T_per_us": k}
    d["field"]["B_mT"] = B
    d["name"] = f"{base.name}_x{x:g}_y{y:g}"
    return RadicalPairParams.model_validate(d)


def min_steps(params: RadicalPairParams, exact: np.ndarray, route: Route, order: int) -> tuple[int | None, float, float]:
    V_ex = visibility(exact)
    for n in N_GRID:
        c = ideal_curve(route, params, RouteConfig(n_steps=n, order=order))
        eV, eC = abs(visibility(c) - V_ex), float(np.max(np.abs(c - exact)))
        if eV < EPS_V and eC < EPS_CURVE:
            return n, eV, eC
    return None, eV, eC


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamiltonian", default=str(default_hamiltonian_path()))
    ap.add_argument("--x", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 9.0])
    ap.add_argument("--y", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0, 2.0])
    a = ap.parse_args(argv)
    base = load_params(a.hamiltonian)
    rows = []
    for x in a.x:
        for y in a.y:
            p = rescaled(base, x, y)
            exact = phi_curve(p)
            V = visibility(exact)
            rec: dict[str, float | int | None] = {"x": x, "y": y, "k_per_us": p.k_S, "B_mT": p.field.B_mT, "V_exact": V}
            for route in ("haberkorn", "quantum_jump"):
                for order in (1, 2):
                    n, eV, eC = min_steps(p, exact, route, order)  # type: ignore[arg-type]
                    rec[f"n_{route}_o{order}"] = n
                    if n is not None:
                        res = route_resources(route, p, RouteConfig.for_grid(n, 8, order=order))  # type: ignore[arg-type]
                        rec[f"cx_{route}_o{order}"] = res["max_two_qubit_gates"]
                    else:
                        rec[f"cx_{route}_o{order}"] = None
            rows.append(rec)
            print(f"x={x:4.1f} y={y:4.2f} k={p.k_S:7.1f}/us B={p.field.B_mT:5.2f}mT V={V:.4f} "
                  f"n(r1,o1/o2)={rec['n_haberkorn_o1']}/{rec['n_haberkorn_o2']} cx={rec['cx_haberkorn_o2']} "
                  f"n(r2,o1/o2)={rec['n_quantum_jump_o1']}/{rec['n_quantum_jump_o2']} cx={rec['cx_quantum_jump_o2']}", flush=True)
    out = RESULTS_ROOT / "regime_scan"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    arr = {k: np.array([(-1 if r[k] is None else r[k]) for r in rows], dtype=float) for k in keys}
    save_results(out / "regime_scan.h5", base, {"rows": arr, "n_grid": np.array(N_GRID), "eps_V": EPS_V, "eps_curve": EPS_CURVE})
    md = ["# Regime feasibility scan ", "",
          f"Base topology/tensors: `{Path(a.hamiltonian).name}`; k_S = k_T = A_zz/x, B = y A_zz/gamma_e. Convergence = "
          f"|V_n - V_exact| < {EPS_V} and max curve error < {EPS_CURVE}; n from {list(N_GRID)}; '-' = not within {N_GRID[-1]} steps.", "",
          "| x = A_zz/k | y = omega/A_zz | k (1/us) | B (mT) | V_exact | n route1 o1/o2 | CX route1 (o2) | n route2 o1/o2 | CX route2 (o2) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: "-" if v is None else str(v)  # noqa: E731
        md.append(f"| {r['x']:g} | {r['y']:g} | {r['k_per_us']:.1f} | {r['B_mT']:.3f} | {r['V_exact']:.4f} | "
                  f"{f(r['n_haberkorn_o1'])}/{f(r['n_haberkorn_o2'])} | {f(r['cx_haberkorn_o2'])} | "
                  f"{f(r['n_quantum_jump_o1'])}/{f(r['n_quantum_jump_o2'])} | {f(r['cx_quantum_jump_o2'])} |")
    md += ["", "Reading guide: the benchmark needs V of at least a few percent *and* n <= ~32 for a few hundred CX. Rows with",
           "both are hardware-feasible regimes; the benchmark uses x = 1, y = 2. Physically, x is the number of hyperfine oscillations per lifetime (/2pi) and y the",
           "Zeeman-to-hyperfine ratio (y ~ 0.03 is geomagnetic for a 1.7 mT tensor)."]
    (out / "regime_scan.md").write_text("\n".join(md) + "\n")
    print(f"written {out / 'regime_scan.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
