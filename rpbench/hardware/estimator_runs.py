"""Route 1 through the IBM Estimator primitive with the runtime's built-in mitigation stack.

The Sampler runs of `run_hardware.py` measure the two electron qubits in the S/T basis and decode the
singlet probability from counts. For route 1 the same quantity is an expectation value, the projector
onto |00> of the two electron qubits after the basis change,

    P_S = (I + Z_0)(I + Z_1) / 4 = (II + Z I + I Z + Z Z) / 4,

so the circuits can be submitted to EstimatorV2 with the final measurements removed, and the runtime's
mitigation applies: Pauli twirling of gates and measurements, twirled readout-error extinction (TREX,
`measure_mitigation`), gate-folding zero-noise extrapolation, and probabilistic error cancellation with
Pauli-Lindblad noise learning (`pec_mitigation`). None of these is available for the post-selected
route 3 (its decode needs the ancilla bit pattern), which is why this file covers route 1 only.

    python -m rpbench.hardware.estimator_runs plan     [--tier route1_est_trex_zne]
    python -m rpbench.hardware.estimator_runs dry-run  [--tier ...]   # noise-free Aer estimator: evs == ideal p_S, yield == ideal
    python -m rpbench.hardware.estimator_runs local-test [--tier ...] # retrieve path on the Kingston noise model (runtime local mode)
    python -m rpbench.hardware.estimator_runs submit   --tier ... --confirm
    python -m rpbench.hardware.estimator_runs retrieve

Implemented and checked on a noise-free estimator and in local mode; never submitted to hardware. Cost: 200 pubs
per tier; with ZNE at three noise factors and twirling the QPU time is several times a Sampler run of the
same circuits, and PEC multiplies it again by the sampling overhead, so submit `route1_est_trex_zne` first
and read its usage from the job before deciding on `route1_est_pec`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from rpbench.benchmarks.anisotropy_visibility import visibility_fit
from rpbench.circuits.encoding import nuclear_configs
from rpbench.circuits.routes import RouteConfig, ideal_yield, layout_for, route1_circuits, route1_yield_from_grid
from rpbench.classical.exact_solver import singlet_yield
from rpbench.hardware.run_hardware import N_STEPS, PENDING, _service, _thetas
from rpbench.results import RESULTS_ROOT
from rpbench.params import default_hamiltonian_path, load_params

A = RESULTS_ROOT / "phase5" / "analysis"

TWIRL = {"enable_gates": True, "enable_measure": True, "num_randomizations": "auto", "shots_per_randomization": "auto"}
TIERS: dict[str, dict[str, Any]] = {
    # the kingston pinned layout of minimal_raw (PASS, level 0.846): the cleanest baseline to mitigate against
    "route1_est_trex_zne": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "shots": 800, "layout": [122, 123, 124, 136],
                            "options": {"resilience_level": 0, "twirling": TWIRL,
                                        "resilience": {"measure_mitigation": True, "zne_mitigation": True,
                                                       "zne": {"amplifier": "gate_folding", "noise_factors": (1, 1.5, 2), "extrapolator": ("exponential", "linear")}}}},
    "route1_est_pec": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "shots": 800, "layout": [122, 123, 124, 136],
                       "options": {"resilience_level": 0, "twirling": TWIRL,
                                   "resilience": {"measure_mitigation": True, "pec_mitigation": True, "pec": {"max_overhead": 100}}}},
}


def jobs_file(tier: str, backend: str) -> Path:
    return PENDING / f"est_{tier}_{backend}.json"


def singlet_projector(params: Any) -> SparsePauliOp:
    lay = layout_for("haberkorn", params)
    q0, q1 = lay.electrons
    return SparsePauliOp.from_sparse_list([("", [], 0.25), ("Z", [q0], 0.25), ("Z", [q1], 0.25), ("ZZ", [q0, q1], 0.25)], num_qubits=lay.n_qubits)


def build_pubs(plan: dict[str, Any], params: Any, cfg: RouteConfig) -> tuple[list[Any], list[dict[str, Any]]]:
    """(circuits without final measurement, meta) in the order (theta, config, grid)."""
    thetas = _thetas(plan["n_theta"]); cfgs = nuclear_configs(params.n_nuclei)
    circs, meta = [], []
    for th in thetas:
        for c in cfgs:
            for j, qc in zip(cfg.grid(), route1_circuits(params, float(th), cfg, c)):
                circs.append(qc.remove_final_measurements(inplace=False))
                meta.append({"theta_deg": float(np.rad2deg(th)), "config": c, "grid_index": j})
    return circs, meta


def build_plan(tier: str) -> dict[str, Any]:
    t = TIERS[tier]
    return {"tier": tier, "primitive": "estimator", "route": "haberkorn", **t, "n_steps": int(t.get("n_steps", N_STEPS)),
            "pubs_per_backend": t["n_theta"] * 4 * (t["grid_points"] + 1), "hamiltonian": default_hamiltonian_path().name}


def cmd_plan(a: argparse.Namespace) -> int:
    for tier in ([a.tier] if a.tier else TIERS):
        print(json.dumps(build_plan(tier), indent=2, default=str))
    return 0


def _score(plan: dict[str, Any], params: Any, cfg: RouteConfig, meta: list[dict[str, Any]], evs: np.ndarray, stds: np.ndarray | None) -> dict[str, Any]:
    thetas = sorted({m["theta_deg"] for m in meta}); cfgs = sorted({m["config"] for m in meta}); grid = cfg.grid(); times = cfg.times(params)
    lookup = {(m["theta_deg"], m["config"], m["grid_index"]): i for i, m in enumerate(meta)}
    P = np.array([[[evs[lookup[(th, c, j)]] for j in grid] for c in cfgs] for th in thetas])  # (theta, cfg, grid)
    phi = np.array([np.mean([route1_yield_from_grid(params, times, P[a_, b_]) for b_ in range(len(cfgs))]) for a_ in range(len(thetas))])
    th_rad = np.deg2rad(np.array(thetas))
    ideal = np.array([ideal_yield("haberkorn", params, float(t), cfg) for t in th_rad])
    exact = np.array([singlet_yield(params, float(t)).phi_S for t in th_rad])
    corr = float(np.corrcoef(phi - phi.mean(), ideal - ideal.mean())[0, 1])
    vf = float(visibility_fit(th_rad, phi))
    out = {"theta_deg": thetas, "phi": phi.tolist(), "phi_ideal": ideal.tolist(), "phi_exact": exact.tolist(), "level": float(phi.mean()),
           "V_fit": vf, "V_fit_ideal": float(visibility_fit(th_rad, ideal)), "V_fit_exact": float(visibility_fit(th_rad, exact)), "shape_corr": corr, "pS_per_time": P.tolist()}
    if stds is not None:
        rng = np.random.default_rng(0)
        S = np.array([[[stds[lookup[(th, c, j)]] for j in grid] for c in cfgs] for th in thetas])
        boot = []
        for _ in range(500):
            Pb = P + rng.normal(size=P.shape) * S
            phib = np.array([np.mean([route1_yield_from_grid(params, times, Pb[a_, b_]) for b_ in range(len(cfgs))]) for a_ in range(len(thetas))])
            boot.append(visibility_fit(th_rad, phib))
        out["sd_Vfit"] = float(np.std(boot))
        out["benchmark_pass"] = bool(vf > 3 * out["sd_Vfit"] and corr > 0.5)
    return out


def cmd_dry_run(a: argparse.Namespace) -> int:
    """Noise-free check of the observable and decode: Aer EstimatorV2 on the untranspiled circuits."""
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    params = load_params(default_hamiltonian_path())
    ok = True
    for tier in ([a.tier] if a.tier else TIERS):
        plan = build_plan(tier)
        cfg = RouteConfig.for_grid(plan["n_steps"], plan["grid_points"])
        circs, meta = build_pubs(plan, params, cfg)
        obs = singlet_projector(params)
        est = AerEstimator(options={"default_precision": 0.0})
        res = est.run([(qc, obs) for qc in circs]).result()
        evs = np.array([float(r.data.evs) for r in res])
        sc = _score(plan, params, cfg, meta, evs, None)
        dev = float(np.max(np.abs(np.array(sc["phi"]) - np.array(sc["phi_ideal"]))))
        good = dev < 1e-6
        ok &= good
        print(f"{tier}: {len(circs)} pubs, {int(obs.num_qubits)} qubits; noise-free yield vs ideal_yield max |dev| = {dev:.2e} -> {'OK' if good else 'MISMATCH'}; "
              f"V_fit {sc['V_fit']:.4f} (ideal {sc['V_fit_ideal']:.4f}, exact {sc['V_fit_exact']:.4f})")
    return 0 if ok else 1


def cmd_local_test(a: argparse.Namespace) -> int:
    """The retrieve path end to end on the Kingston noise model: transpile with the pinned layout, run the pubs
    through qiskit-ibm-runtime's EstimatorV2 in local mode (mitigation options are ignored locally), score."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import EstimatorV2
    from rpbench.mitigation.noise_models import fake_backend
    params = load_params(default_hamiltonian_path())
    fb = fake_backend("Kingston")
    for tier in ([a.tier] if a.tier else ["route1_est_trex_zne"]):
        plan = build_plan(tier); cfg = RouteConfig.for_grid(plan["n_steps"], plan["grid_points"])
        circs, meta = build_pubs(plan, params, cfg); obs = singlet_projector(params)
        pm = generate_preset_pass_manager(optimization_level=1, backend=fb, seed_transpiler=0, initial_layout=list(plan["layout"])[: circs[0].num_qubits])
        tqcs = pm.run(circs)
        est = EstimatorV2(mode=fb); est.options.default_shots = int(plan["shots"])
        res = est.run([(tqc, obs.apply_layout(tqc.layout)) for tqc in tqcs]).result()
        evs = np.array([float(r.data.evs) for r in res]); stds = np.array([float(r.data.stds) for r in res])
        sc = _score(plan, params, cfg, meta, evs, stds)
        print(f"{tier} on FakeKingston (no mitigation in local mode): level {sc['level']:.3f}, V_fit {sc['V_fit']:.4f} +/- {sc['sd_Vfit']:.4f} "
              f"(ideal {sc['V_fit_ideal']:.4f}), shape corr {sc['shape_corr']:+.2f} -> {'PASS' if sc['benchmark_pass'] else 'FAIL'}")
    return 0


def cmd_submit(a: argparse.Namespace) -> int:
    if not a.confirm:
        print("Nothing submitted. This uses QPU time on your account; repeat with --confirm to submit."); return 1
    PENDING.mkdir(parents=True, exist_ok=True)
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import Batch, EstimatorV2
    plan = build_plan(a.tier)
    svc = _service()
    params = load_params(default_hamiltonian_path())
    cfg = RouteConfig.for_grid(plan["n_steps"], plan["grid_points"])
    circs, meta = build_pubs(plan, params, cfg)
    obs = singlet_projector(params)
    for bname in plan["backends"]:
        jf = jobs_file(a.tier, bname)
        if jf.exists():
            raise FileExistsError(f"{jf} exists: this tier was already submitted on {bname}")
        backend = svc.backend(bname)
        phys = list(plan["layout"])[: circs[0].num_qubits]
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0, initial_layout=phys)
        tqcs = pm.run(circs)
        pubs = [(tqc, obs.apply_layout(tqc.layout)) for tqc in tqcs]
        with Batch(backend=backend) as batch:
            est = EstimatorV2(mode=batch)
            est.options.update(**plan["options"])
            est.options.default_shots = int(plan["shots"])
            job = est.run(pubs)
            tags = [{**m, "backend": bname, "index_in_job": i, "job_id": job.job_id()} for i, m in enumerate(meta)]
            jf.write_text(json.dumps({"plan": {**plan, "backends": [bname]}, "tags": tags, "submitted_at": time.time()}, indent=2, default=str))
            print(f"[{bname}] submitted estimator job {job.job_id()} with {len(pubs)} pubs; tags in {jf}", flush=True)
    return 0


def cmd_retrieve(a: argparse.Namespace) -> int:
    svc = _service()
    params = load_params(default_hamiltonian_path())
    files = sorted(PENDING.glob("est_*.json"))
    if not files:
        print("no estimator jobs files"); return 1
    for jf in files:
        run = json.loads(jf.read_text()); plan, tags = run["plan"], run["tags"]
        bname, tier = plan["backends"][0], plan["tier"]
        cfg = RouteConfig.for_grid(int(plan["n_steps"]), int(plan["grid_points"]))
        jid = tags[0]["job_id"]; job = svc.job(jid)
        st = str(job.status())
        if "DONE" not in st.upper():
            print(f"{bname}__{tier}: job {jid} is {st}; skipping"); continue
        res = job.result()
        evs = np.array([float(res[t["index_in_job"]].data.evs) for t in tags])
        stds = np.array([float(res[t["index_in_job"]].data.stds) for t in tags])
        sc = _score(plan, params, cfg, tags, evs, stds)
        sc.update({"backend": bname, "tier": tier, "job_id": jid, "options": plan["options"], "usage_s": getattr(job, "usage", lambda: None)()})
        A.mkdir(parents=True, exist_ok=True)
        (A / f"estimator_{tier}_{bname}.json").write_text(json.dumps(sc, indent=2, default=str))
        print(f"{bname}__{tier}: level {sc['level']:.3f}, V_fit {sc['V_fit']:.4f} +/- {sc['sd_Vfit']:.4f} (ideal {sc['V_fit_ideal']:.4f}), "
              f"shape corr {sc['shape_corr']:+.2f} -> {'PASS' if sc['benchmark_pass'] else 'FAIL'}; usage {sc['usage_s']} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "dry-run", "local-test", "submit", "retrieve"):
        sp = sub.add_parser(name)
        sp.add_argument("--tier", default=None, choices=list(TIERS), required=(name == "submit"))
        if name == "submit":
            sp.add_argument("--confirm", action="store_true", help="really submit; uses QPU time on your account")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "dry-run": cmd_dry_run, "local-test": cmd_local_test, "submit": cmd_submit, "retrieve": cmd_retrieve}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
