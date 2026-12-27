"""Score the stored hardware runs from their measured counts. Offline and deterministic.

    python -m rpbench.hardware.score                      # score every stored run, write results/phase5/
    python -m rpbench.hardware.score --run <key> [...]    # only print the score of these runs
    python -m rpbench.hardware.score --check              # recompute and compare with the committed results

The verdict has two parts, both needed for a PASS:

  * detection: the fitted visibility V_fit exceeds 3 standard deviations of its own shot noise;
  * shape: the measured yield curve correlates (> 0.5) with the Trotter-limited reference, the noise-free value
    of the same circuits. V_fit alone is sign-blind: a curve with a dip where the peak should be scores as high
    as a correct one.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from typing import Any

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import visibility, visibility_fit
from rpbench.circuits.routes import RouteConfig, ideal_yield
from rpbench.classical.exact_solver import singlet_yield
from rpbench.hardware.dataset import DATA, load_run, run_keys
from rpbench.hardware.decode import quantities, route_of, yields
from rpbench.hardware.run_hardware import configs_for, params_for
from rpbench.io_hdf5 import save_results
from rpbench.mitigation.zne import extrapolate
from rpbench.params import default_hamiltonian_path, load_params
from rpbench.results import RESULTS_ROOT, Check, VerifierResult, json_default

P5 = RESULTS_ROOT / "phase5"
N_BOOT = 500
SIGMAS, MIN_CORR = 3.0, 0.5
ROUTE_NO = {"haberkorn": 1, "quantum_jump": 2, "post_selection": 3}


def score_run(run: dict[str, Any], n_boot: int = N_BOOT) -> dict[str, Any]:
    """Everything the benchmark reports for one run (see the module docstring for the verdict)."""
    plan = run["plan"]
    route = route_of(plan)
    cfg = RouteConfig.for_grid(int(plan["n_steps"]), int(plan["grid_points"]))
    params = params_for(plan); cfgs = configs_for(plan, params)
    grid, times = cfg.grid(), cfg.times(params)
    thetas = np.deg2rad(np.linspace(0.0, 180.0, int(plan["n_theta"])))
    folds = [float(f) for f in plan["folds"]]
    shots = int(plan["shots"])
    Q = np.array([quantities(run, list(np.rad2deg(thetas)), cfgs, grid, f)[0] for f in folds])  # (fold, theta, config, grid)
    curves = yields(route, params, times, Q).mean(axis=2)
    raw = curves[0]

    def zne(c: np.ndarray) -> np.ndarray:
        return extrapolate(np.array(folds), c, "linear")

    mitigated = zne(curves) if len(folds) > 1 else raw
    # Shot-noise bootstrap at the level of the measured counts: every per-time quantity is a binomial proportion
    # over `shots` shots, and the yield is a fixed linear functional of them. Resampling the *yield* as if it were
    # a proportion would overstate the route-1 sd by about 2x and understate the route-3 sd by about 1.6x.
    rng = np.random.default_rng(0)
    Qc = np.clip(Q, 0, 1)
    boot_raw = np.array([visibility_fit(thetas, yields(route, params, times, rng.binomial(shots, Qc[:1]) / shots).mean(axis=2)[0]) for _ in range(n_boot)])
    boot_zne = (np.array([visibility_fit(thetas, zne(yields(route, params, times, rng.binomial(shots, Qc) / shots).mean(axis=2))) for _ in range(n_boot)])
                if len(folds) > 1 else boot_raw)
    exact = np.array([singlet_yield(params, float(t)).phi_S for t in thetas])
    ideal = np.array([ideal_yield(route, params, float(t), cfg, cfgs) for t in thetas])
    V, sd = visibility_fit(thetas, raw), float(np.std(boot_raw))
    corr = float(np.corrcoef(raw - raw.mean(), ideal - ideal.mean())[0, 1])
    return {"backend": plan["backends"][0], "tier": plan["tier"], "route": route, "folds": np.array(folds), "phi_per_fold": curves,
            "phi_raw": raw, "phi_zne": mitigated, "V_raw": visibility(raw), "V_zne": visibility(mitigated), "V_fit_raw": V,
            "V_fit_zne": visibility_fit(thetas, mitigated), "boot_Vfit_raw": boot_raw, "boot_Vfit_zne": boot_zne, "sd_Vfit_raw": sd,
            "sd_Vfit_zne": float(np.std(boot_zne)), "shots": shots, "n_steps": int(plan["n_steps"]), "grid_points": int(plan["grid_points"]),
            "theta_deg": np.rad2deg(thetas), "phi_exact": exact, "phi_ideal": ideal, "V_fit_ideal": visibility_fit(thetas, ideal),
            "phi_level_raw": float(raw.mean()), "n_qubits": params.n_spins, "n_configs": len(cfgs), "shape_corr_raw": corr,
            "V_fit_signed_raw": float(np.sign(corr) * V), "benchmark_pass": bool(V > SIGMAS * sd and corr > MIN_CORR)}


def checks_for(key: str, r: dict[str, Any]) -> list[Check]:
    """A device that fails the benchmark is a result, not a fault of the pipeline, so these are warnings."""
    sd, corr = r["sd_Vfit_raw"], r["shape_corr_raw"]
    out = [Check(name=f"anisotropy_detected[{key}]", passed=bool(r["V_fit_raw"] > SIGMAS * sd), measured=r["V_fit_raw"], threshold=SIGMAS * sd,
                 comparison=">", severity="warning", detail=f"raw V_fit vs 3 sigma of its shot noise (sigma={sd:.4f})"),
           Check(name=f"benchmark_verdict[{key}]", passed=r["benchmark_pass"], measured=corr, threshold=MIN_CORR, comparison=">", severity="warning",
                 detail=("PASS" if r["benchmark_pass"] else "FAIL") + f": shape correlation with the reference = {corr:.2f}")]
    if len(r["folds"]) > 1:
        e_raw, e_zne = abs(r["V_fit_raw"] - r["V_fit_ideal"]), abs(r["V_fit_zne"] - r["V_fit_ideal"])
        out.append(Check(name=f"zne_improves_V_fit[{key}]", passed=bool(e_zne < e_raw), measured=e_zne, threshold=e_raw, severity="warning",
                         detail=f"noise scales {r['folds'].tolist()}: |raw - ideal|={e_raw:.4f} -> |zne - ideal|={e_zne:.4f}"))
    return out


def row(r: dict[str, Any], note: str = "") -> dict[str, Any]:
    keys = ("backend", "tier", "route", "n_steps", "shots", "V_raw", "V_zne", "V_fit_raw", "V_fit_zne", "sd_Vfit_raw", "sd_Vfit_zne", "V_fit_ideal",
            "phi_level_raw", "shape_corr_raw", "benchmark_pass")
    return {**{k: r[k] for k in keys}, "folds": ",".join(f"{f:g}" for f in r["folds"]), "n_theta": len(r["theta_deg"]), "note": note}


def table(rows: list[dict[str, Any]]) -> str:
    lines = ["| run | route | steps | level | V_fit raw | noise-free V_fit | shape corr | verdict |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['backend']} / {r['tier']} | {ROUTE_NO[r['route']]} | {r['n_steps']} | {r['phi_level_raw']:.3f} | {r['V_fit_raw']:.3f} +/- {r['sd_Vfit_raw']:.3f} "
                     f"| {r['V_fit_ideal']:.3f} | {r['shape_corr_raw']:+.2f} | {'PASS' if r['benchmark_pass'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


def retest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Repeats of the same configuration on the same qubits (tier suffix _rN)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[f"{r['backend']}__{re.sub(r'_r[0-9]+$', '', r['tier'])}"].append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        stats = {name: np.array([r[k] for r in rs]) for name, k in (("level", "phi_level_raw"), ("V_fit", "V_fit_raw"), ("shape_corr", "shape_corr_raw"))}
        out[key] = {"n": len(rs), "passed": sum(r["benchmark_pass"] for r in rs),
                    **{k: {"values": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))} for k, v in stats.items()}}
    return out


def score_all() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """(full records per run, the content of results/phase5/metrics.json)"""
    notes = json.loads((DATA / "notes.json").read_text()) if (DATA / "notes.json").exists() else {}
    recs = {k: score_run(load_run(k)) for k in run_keys()}
    rows = [row(r, notes.get(k, "")) for k, r in recs.items()]
    return recs, json.loads(json.dumps({"rows": rows, "retest": retest(rows)}, default=json_default))


def compare(new: Any, old: Any, tol: float = 1e-9, path: str = "") -> list[str]:
    """Differences between two JSON trees, numbers compared to `tol`."""
    if isinstance(new, dict) and isinstance(old, dict):
        return [d for k in sorted(set(new) | set(old)) for d in (compare(new[k], old[k], tol, f"{path}/{k}") if k in new and k in old else [f"{path}/{k}: only on one side"])]
    if isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        return [d for i, (x, y) in enumerate(zip(new, old)) for d in compare(x, y, tol, f"{path}[{i}]")]
    if isinstance(new, (int, float)) and isinstance(old, (int, float)):
        return [] if abs(new - old) <= tol else [f"{path}: {old} -> {new}"]
    return [] if new == old else [f"{path}: {old!r} -> {new!r}"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", help="score only these runs and write nothing")
    ap.add_argument("--check", action="store_true", help="compare with results/phase5/metrics.json and write nothing")
    a = ap.parse_args(argv)
    if a.run:
        print(table([row(score_run(load_run(k))) for k in a.run]))
        return 0
    recs, metrics = score_all()
    print(table(metrics["rows"]))
    for k, g in metrics["retest"].items():
        print(f"{k}: {g['passed']}/{g['n']} PASS, " + ", ".join(f"{s} {g[s]['mean']:.3f} +/- {g[s]['sd']:.3f}" for s in ("level", "V_fit", "shape_corr")))
    if a.check:
        diff = compare(metrics, json.loads((P5 / "metrics.json").read_text()))
        print("\n".join(diff) if diff else "\nidentical to results/phase5/metrics.json")
        return 1 if diff else 0
    P5.mkdir(parents=True, exist_ok=True)
    save_results(P5 / "phase5.h5", load_params(default_hamiltonian_path()), dict(recs))
    (P5 / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    verdicts = VerifierResult(phase=5, checks=[c for k, r in recs.items() for c in checks_for(k, r)])
    (P5 / "verifier.json").write_text(verdicts.model_dump_json(indent=2) + "\n")
    print(f"written to {P5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
