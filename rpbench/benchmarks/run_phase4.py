"""Phase 4 runner: full simulator pass with IBM device noise models -- theta sweep x three
routes x {raw, ZNE, PEC} on two device models, the simulator version of Table 1, the
mitigation verifier and the result pack.

    python -m rpbench.benchmarks.run_phase4 [--quick] [--devices Sherbrooke Torino]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import selected_score, visibility, visibility_bootstrap, visibility_fit, visibility_or_nan
from rpbench.circuits.routes import ROUTES, Route, RouteConfig, ideal_yield, route_circuits
from rpbench.classical.exact_solver import singlet_yield
from rpbench.mitigation.integrity import check_mitigation_improves_v
from rpbench.mitigation.noise_models import DEFAULT_DEVICES, device_backend, device_summary, two_qubit_error_for_circuit
from rpbench.mitigation.pec import depolarizing_rate_from_infidelity, quasi_probability, run_route_pec
from rpbench.mitigation.zne import SCALE_FACTORS, bootstrap_zne_visibility, run_route_zne
from rpbench.results import RESULTS_ROOT, ResultPack, RunPlan, VerifierResult
from rpbench.io_hdf5 import load_results, save_results
from rpbench.params import HAMILTONIAN_DIR, load_params, default_hamiltonian_path


def v_noise_floor(ideal_curve: np.ndarray, sigma_phi: float, n_boot: int = 500, seed: int = 0) -> float:
    """V is a range statistic: adding zero-mean noise of sd sigma_phi to every Phi(theta) raises it.
    This is the V one would measure with *no bias* and this estimator noise -- the floor any
    mitigation result has to be read against."""
    rng = np.random.default_rng(seed)
    return float(np.mean([visibility(np.clip(ideal_curve + rng.normal(0, sigma_phi, ideal_curve.shape), 1e-6, 1)) for _ in range(n_boot)]))


def table1_markdown(rows: list[dict]) -> str:
    out = ["| device model | route | n_steps | mitigation | V | 95% CI | V_ideal (Trotter-limited) | V_exact | |V - V_ideal| | 2q gates (total) | shots (total) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['device']} | {r['route']} | {r['n_steps']} | {r['mitigation']} | {r['V']:.4f} | [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | "
                   f"{r['V_ideal']:.4f} | {r['V_exact']:.4f} | {abs(r['V'] - r['V_ideal']):.4f} | {r['two_qubit_gates']:.3g} | {r['shots']:.3g} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamiltonian", default=str(default_hamiltonian_path()))
    ap.add_argument("--devices", nargs="+", default=list(DEFAULT_DEVICES))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-steps", type=int, default=16, help="Trotter steps for raw/ZNE (benchmark depth; ~190 2q gates on route 1)")
    ap.add_argument("--pec-n-steps", type=int, default=4, help="PEC depth in benchmark Trotter steps (gamma^N ~ 2); window truncated accordingly")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--pec-samples", type=int, default=256)
    ap.add_argument("--pec-shots", type=int, default=40000, help="shots per circuit for raw and PEC at PEC depth")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    params = load_params(a.hamiltonian)
    thetas = params.thetas if not a.quick else np.deg2rad(np.linspace(0, 180, 5))
    routes: list[Route] = list(ROUTES) if not a.quick else ["haberkorn"]
    cfg = RouteConfig.for_grid(a.n_steps, 8)
    # PEC depth: the same Trotter step as the benchmark, truncated to pec_n_steps steps (T_max = pec_n_steps/n_steps
    # of the benchmark window, tail extrapolated by the estimator). Keeping dt fixed keeps the quadrature and the
    # Trotter discretisation meaningful; only the integration window shrinks. The ideal reference uses the same window.
    cfg_pec = RouteConfig.for_grid(a.pec_n_steps, 4, T_max_lifetimes=cfg.T_max_lifetimes * a.pec_n_steps / a.n_steps)
    shots = a.shots if not a.quick else 200
    n_samples = a.pec_samples if not a.quick else 8
    pec_shots = a.pec_shots if not a.quick else 400

    plan = RunPlan(phase=4, title="Simulator pass with IBM device noise models, ZNE and PEC", hamiltonian=Path(a.hamiltonian).name,
                     seeds=[a.seed],
                     inputs={"devices": a.devices, "routes": routes, "n_steps": cfg.n_steps, "measure_every": cfg.measure_every,
                             "pec_n_steps": cfg_pec.n_steps, "pec_T_max_lifetimes": cfg_pec.T_max_lifetimes, "shots_per_circuit": shots, "zne_scale_factors": list(SCALE_FACTORS),
                             "zne_extrapolation": "linear", "selected_score": selected_score(), "pec_samples_per_circuit": n_samples, "pec_shots_per_circuit": pec_shots, "theta_deg": np.rad2deg(thetas).tolist()})
    pack = ResultPack(plan=plan)
    pack.log("start")
    exact = np.array([singlet_yield(params, float(t)).phi_S for t in thetas])
    V_exact = visibility(exact)
    ideal_V = {r: visibility(np.array([ideal_yield(r, params, float(t), cfg) for t in thetas])) for r in routes}
    ideal_V_pec = {r: visibility(np.array([ideal_yield(r, params, float(t), cfg_pec) for t in thetas])) for r in routes}

    devices: dict[str, dict] = {}
    rows: list[dict] = []
    import pickle
    ckpt_dir = RESULTS_ROOT / "phase4" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for dev in a.devices:
        backend = device_backend(dev, seed=a.seed)
        summary = device_summary(backend.fake)
        pack.log("device", **{k: v for k, v in summary.items() if k != "two_qubit_gates"})
        dres: dict[str, dict] = {"summary": {k: (v if not isinstance(v, list) else ",".join(v)) for k, v in summary.items()}, "routes": {}}
        for r in routes:
            ckpt = ckpt_dir / f"{dev}_{r}_n{cfg.n_steps}_pec{cfg_pec.n_steps}T{cfg_pec.T_max_lifetimes:.2f}_s{shots}_{'quick' if a.quick else 'full'}.pkl"
            if ckpt.exists():
                saved = pickle.load(open(ckpt, "rb"))
                dres["routes"][r] = saved["result"]
                rows.extend(saved["rows"])
                print(f"[{dev}] {r:15s} restored from checkpoint", flush=True)
                pack.log("checkpoint_restored", device=dev, route=r)
                continue
            n_rows_before = len(rows)
            t0 = time.perf_counter()
            zne = run_route_zne(r, params, cfg, shots, backend, SCALE_FACTORS, thetas, "linear", log=pack.log)
            boot_raw = visibility_bootstrap(zne.phi_per_config_per_scale[0], shots, n_boot=500, seed=a.seed)
            rng = np.random.default_rng(a.seed)
            bootV_raw = np.array([visibility(rng.binomial(shots, np.clip(zne.phi_per_config_per_scale[0], 0, 1)).mean(axis=1) / shots) for _ in range(500)])
            bootV_zne = bootstrap_zne_visibility(zne, shots, n_boot=500, seed=a.seed)
            # fit-based score: same resampling, different statistic
            from rpbench.mitigation.zne import extrapolate
            rngf = np.random.default_rng(a.seed + 7)
            pcs_ = np.clip(zne.phi_per_config_per_scale, 0, 1)
            bootVf_raw = np.array([visibility_fit(thetas, rngf.binomial(shots, pcs_[0]).mean(axis=1) / shots) for _ in range(500)])
            bootVf_zne = np.array([visibility_fit(thetas, extrapolate(zne.scales, rngf.binomial(shots, pcs_).mean(axis=2) / shots, zne.method)) for _ in range(500)])
            V_raw, V_zne = visibility(zne.raw), visibility(zne.mitigated)
            ideal_curve = np.array([ideal_yield(r, params, float(t), cfg) for t in thetas])
            sd_raw_phi = float(np.std(zne.phi_per_config_per_scale[0], axis=1).mean() / np.sqrt(zne.phi_per_config_per_scale.shape[2]))
            floor_raw = v_noise_floor(ideal_curve, np.sqrt(0.25 / (shots * zne.phi_per_config_per_scale.shape[2])), seed=a.seed)
            floor_zne = v_noise_floor(ideal_curve, float(np.std(zne.mitigated - ideal_curve)), seed=a.seed)
            print(f"[{dev}] {r:15s} n={cfg.n_steps} raw V={V_raw:.4f} ZNE V={V_zne:.4f} ideal {ideal_V[r]:.4f} exact {V_exact:.4f} "
                  f"noise floors raw {floor_raw:.4f} zne {floor_zne:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
            rows.append({"device": dev, "route": r, "n_steps": cfg.n_steps, "mitigation": "raw", "V": V_raw, "ci_lo": boot_raw[1], "ci_hi": boot_raw[2],
                         "V_ideal": ideal_V[r], "V_exact": V_exact, "two_qubit_gates": zne.runs[0].total_two_qubit_gates, "shots": zne.runs[0].total_shots})
            rows.append({"device": dev, "route": r, "n_steps": cfg.n_steps, "mitigation": "ZNE", "V": V_zne, "ci_lo": float(np.percentile(bootV_zne, 2.5)),
                         "ci_hi": float(np.percentile(bootV_zne, 97.5)), "V_ideal": ideal_V[r], "V_exact": V_exact,
                         "two_qubit_gates": zne.total_two_qubit_gates, "shots": zne.total_shots})
            # PEC at its affordable depth, with its own raw reference at the same depth
            t0 = time.perf_counter()
            tq = backend.transpile(route_circuits(r, params, float(thetas[0]), cfg_pec, 0))
            e_used = float(np.mean([two_qubit_error_for_circuit(backend.fake, t) for t in tq]))
            p_learned = depolarizing_rate_from_infidelity(e_used)
            pec = run_route_pec(r, params, cfg_pec, pec_shots, n_samples, backend, p_learned, thetas, seed=a.seed, log=pack.log)
            V_praw, V_pec = visibility(pec.raw), visibility_or_nan(pec.mitigated)
            chunkV = np.array([visibility_or_nan(c) for c in pec.chunk_curves])
            rng = np.random.default_rng(a.seed + 1)
            bootV_pec = np.array([visibility_or_nan(pec.chunk_curves[rng.integers(0, len(pec.chunk_curves), len(pec.chunk_curves))].mean(axis=0)) for _ in range(500)])
            bootV_pec = bootV_pec[np.isfinite(bootV_pec)] if np.isfinite(bootV_pec).sum() >= 10 else np.array([V_pec] * 10)
            n_eff = pec_shots * 2**params.n_nuclei
            bootV_praw = np.array([visibility_or_nan(rng.binomial(n_eff, np.clip(pec.raw, 1e-6, 1 - 1e-6)) / n_eff) for _ in range(500)])
            bootV_praw = bootV_praw[np.isfinite(bootV_praw)] if np.isfinite(bootV_praw).sum() >= 10 else np.array([V_praw] * 10)
            rngf = np.random.default_rng(a.seed + 8)
            bootVf_praw = np.array([visibility_fit(thetas, rngf.binomial(n_eff, np.clip(pec.raw, 1e-6, 1 - 1e-6)) / n_eff) for _ in range(500)])
            bootVf_pec = np.array([visibility_fit(thetas, pec.chunk_curves[rngf.integers(0, len(pec.chunk_curves), len(pec.chunk_curves))].mean(axis=0)) for _ in range(500)])
            gamma = quasi_probability(p_learned)[2]
            ideal_curve_pec = np.array([ideal_yield(r, params, float(t), cfg_pec) for t in thetas])
            floor_pec = v_noise_floor(ideal_curve_pec, float(np.std(pec.mitigated - ideal_curve_pec)), seed=a.seed)
            print(f"[{dev}] {r:15s} PEC n={cfg_pec.n_steps} p_learned={p_learned:.4f} gamma^N={pec.gamma_N_max:.2f} raw V={V_praw:.4f} PEC V={V_pec:.4f} ideal {ideal_V_pec[r]:.4f} "
                  f"failed={pec.failed_fraction:.2f} noise floor pec {floor_pec:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
            rows.append({"device": dev, "route": r, "n_steps": cfg_pec.n_steps, "mitigation": "raw (PEC depth)", "V": V_praw,
                         "ci_lo": float(np.percentile(bootV_praw, 2.5)), "ci_hi": float(np.percentile(bootV_praw, 97.5)), "V_ideal": ideal_V_pec[r],
                         "V_exact": V_exact, "two_qubit_gates": pec.total_two_qubit_gates / (n_samples + 1), "shots": pec.total_shots / 2})
            rows.append({"device": dev, "route": r, "n_steps": cfg_pec.n_steps, "mitigation": "PEC", "V": V_pec, "ci_lo": float(np.percentile(bootV_pec, 2.5)),
                         "ci_hi": float(np.percentile(bootV_pec, 97.5)), "V_ideal": ideal_V_pec[r], "V_exact": V_exact,
                         "two_qubit_gates": pec.total_two_qubit_gates, "shots": pec.total_shots})
            dres["routes"][r] = {
                "zne": {"n_steps": cfg.n_steps, "scales": zne.scales, "phi_per_scale": zne.phi_per_scale, "phi_mitigated": zne.mitigated,
                        "V_raw": V_raw, "V_mitigated": V_zne, "V_ideal_same_cfg": ideal_V[r], "boot_V_raw": bootV_raw, "boot_V_mitigated": bootV_zne,
                        "two_qubit_gates_total": zne.total_two_qubit_gates, "shots_total": zne.total_shots,
                        "phi_ideal": ideal_curve, "V_noise_floor_raw_shots": floor_raw, "V_noise_floor_zne_spread": floor_zne,
                        "boot_Vfit_raw": bootVf_raw, "boot_Vfit_mitigated": bootVf_zne},
                "pec": {"n_steps": cfg_pec.n_steps, "p_learned": p_learned, "gamma": gamma, "gamma_N_max": pec.gamma_N_max, "n_two_qubit_max": pec.n_two_qubit_max,
                        "phi_raw": pec.raw, "phi_mitigated": pec.mitigated, "chunk_curves": pec.chunk_curves,
                        "V_raw": V_praw, "V_mitigated": V_pec, "V_ideal_same_cfg": ideal_V_pec[r], "boot_V_raw": bootV_praw, "boot_V_mitigated": bootV_pec,
                        "chunk_V": chunkV, "two_qubit_gates_total": pec.total_two_qubit_gates, "shots_total": pec.total_shots,
                        "failed_fraction": pec.failed_fraction, "phi_ideal": ideal_curve_pec, "V_noise_floor_pec_spread": floor_pec,
                        "boot_Vfit_raw": bootVf_praw, "boot_Vfit_mitigated": bootVf_pec},
            }
            pickle.dump({"result": dres["routes"][r], "rows": rows[n_rows_before:]}, open(ckpt, "wb"))
        devices[dev] = dres

    # PEC overhead scaling with depth (a result, not a bug): gamma^N for the benchmark-depth circuits
    overhead = {}
    for dev in a.devices:
        backend = device_backend(dev, seed=a.seed)
        per_route = {}
        for r in routes:
            tq = backend.transpile(route_circuits(r, params, float(thetas[0]), cfg, 0))
            n2 = max(sum(1 for inst in t.data if len(inst.qubits) == 2) for t in tq)
            p_l = depolarizing_rate_from_infidelity(float(np.mean([two_qubit_error_for_circuit(backend.fake, t) for t in tq])))
            per_route[r] = {"n_two_qubit_max": n2, "gamma": quasi_probability(p_l)[2], "gamma_N": quasi_probability(p_l)[2] ** n2,
                            "shots_for_unit_variance": quasi_probability(p_l)[2] ** (2 * n2)}
        overhead[dev] = per_route

    h5 = save_results(RESULTS_ROOT / "phase4" / "phase4.h5", params, {"theta_deg": np.rad2deg(thetas), "phi_exact": exact, "V_exact": V_exact,
                                                                         "selected_score": selected_score(), "trotter_order": cfg.order,
                                                                         "devices": devices, "pec_overhead_at_benchmark_depth": overhead})
    pack.add_artifact("phase4_h5", h5)
    table = table1_markdown(rows)
    tpath = RESULTS_ROOT / "phase4" / "table1_simulator.md"
    tpath.write_text("# Table 1 (simulator version): benchmark score V by device model x route x mitigation\n\n" + table + "\n")
    pack.add_artifact("table1_simulator", tpath)
    checks = check_mitigation_improves_v(load_results(h5))
    pack.verifier = VerifierResult(phase=4, checks=checks)
    pack.metrics = {"V_exact": V_exact, "rows": rows, "pec_overhead_at_benchmark_depth": overhead}
    pack.notes.append("PEC is run at reduced depth (same Trotter dt, truncated window, tail extrapolated; ideal reference uses the same window): "
                      "at benchmark depth the sampling overhead gamma^(2N) is recorded in pec_overhead_at_benchmark_depth.")
    out = pack.write()
    pack.log("done", passed=pack.verifier.passed)
    print(table)
    print(pack.verifier.render())
    print(f"results: {out}")
    return 0 if pack.verifier.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
