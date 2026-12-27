"""Run the benchmark on IBM Quantum hardware: plan, submit, download.

    python -m rpbench.hardware.run_hardware plan [--tier minimal_raw]          # job list, QPU-time and cost estimate
    python -m rpbench.hardware.run_hardware submit --tier minimal_raw --backends ibm_kingston --confirm
    python -m rpbench.hardware.run_hardware retrieve                           # download finished jobs into data/hardware/
    python -m rpbench.hardware.run_hardware status
    python -m rpbench.hardware.score                                           # score every stored run (offline)

`submit` spends QPU time on your own account and does nothing without --confirm. Credentials are never handled
here: save them once with
    python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='<API key>', instance='<CRN>')"

Tiers with a `layout` or `avoid_qubits` entry are tied to the device they were written for. On another device
use a tier without them, such as `minimal_raw`; one layout is then chosen and pinned for the whole run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpbench.circuits.encoding import nuclear_configs
from rpbench.circuits.routes import RouteConfig, route1_circuits, route3_circuits
from rpbench.circuits.trotter import resources
from rpbench.hardware.dataset import DATA, run_keys, save_run
from rpbench.hardware.decode import route_of
from rpbench.params import default_hamiltonian_path, load_params

PENDING = DATA / "pending"   # tags of submitted, not yet downloaded jobs


def jobs_file(tier: str, backend: str) -> Path:
    return PENDING / f"jobs_{tier}_{backend}.json"


def pending_files() -> list[Path]:
    return sorted(PENDING.glob("jobs_*.json"))


# cost model (documented assumptions; the plan prints them so they can be replaced)
SEC_PER_SHOT = 5e-4          # ~0.5 ms per shot incl. circuit, readout and repetition delay for ~1-2k-layer circuits
SEC_PER_CIRCUIT = 0.05       # per-circuit compilation/loading overhead inside a batch
USD_PER_MIN_PAYG = 96.0      # IBM pay-as-you-go list price
FREE_MIN_PER_MONTH = 10.0    # Open Plan

TIERS: dict[str, dict[str, Any]] = {
    # route 1 only; ZNE folds; theta points; measurement grid; shots per circuit
    "minimal":  {"backends": ["ibm_torino"], "n_theta": 10, "grid_points": 4, "folds": (1, 3), "shots": 1200},
    # partial folding: fold the first m of j Trotter steps so the noise scale is 1.5 / 2 instead of 3 (fold 3 was fully depolarised)
    "zne_partial": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1, 1.5, 2), "shots": 1200},
    # raw only, with the pinned layout: the level measurement that the first kingston run got wrong at t = 0
    "minimal_raw": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800},
    # follow-ups after the first analysis: fez without its defective hub qubit; route 3 on hardware
    "fez_avoid23": {"backends": ["ibm_fez"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "avoid_qubits": [23]},
    "route3_raw": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "route": "post_selection"},
    # controls for the route-3 failure on kingston (2026-11-22): route 1 on the same physical qubits (same day),
    # and route 1 with the 16 ancilla measure+reset cycles replaced by idle delays of the same duration
    "route1_r3layout": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "layout": [67, 68, 57, 66]},
    "route1_idle": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "layout": [67, 68, 57, 66], "idle_us_per_check": 4.4},
    # route 3 rerun pinned to the same qubits as route3_raw, submitted the same day as the two controls
    "route3_rerun": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "route": "post_selection", "layout": [67, 68, 57, 66, 59]},
    # dynamical decoupling during the idle windows (X - X echo inside each window): if the idle-time coherent
    # error is what inverts route 3, these should pass where route1_idle failed
    "route1_idle_dd": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "layout": [67, 68, 57, 66], "idle_us_per_check": 4.4, "dd": True},
    "route3_dd": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "route": "post_selection", "layout": [67, 68, 57, 66, 59], "idle_us_per_check": 4.4, "dd": True},
    # half the idle windows: route 3 at 8 steps (convergence gate passed at 8 steps, error 1.4e-3) with the echo
    "route3_dd_8": {"backends": ["ibm_kingston"], "n_theta": 10, "grid_points": 4, "folds": (1,), "shots": 800, "route": "post_selection", "layout": [67, 68, 57, 66, 59], "idle_us_per_check": 4.4, "dd": True, "n_steps": 8},
    "standard": {"backends": ["ibm_torino", "ibm_sherbrooke"], "n_theta": 10, "grid_points": 8, "folds": (1, 3, 5), "shots": 4000},
    "full":     {"backends": ["ibm_torino", "ibm_sherbrooke"], "n_theta": 19, "grid_points": 8, "folds": (1, 3, 5), "shots": 4000},
}
# test-retest repeats (same qubits as the run they repeat); the suffix keeps the jobs file and run key distinct
TIERS["route3_dd_8_r2"] = dict(TIERS["route3_dd_8"])
TIERS["route3_dd_8_r3"] = dict(TIERS["route3_dd_8"])
TIERS["minimal_raw_r2"] = {**TIERS["minimal_raw"], "layout": [122, 123, 124, 136]}
# third device: 6 angles instead of 10 (120 circuits, ~30 s)
TIERS["marrakesh6"] = {"backends": ["ibm_marrakesh"], "n_theta": 6, "grid_points": 4, "folds": (1,), "shots": 800}
# Defined but not run yet.
# 8 qubits: the scaled model with 6 nuclei, all on S1, 6 angles, 4 sampled nuclear configurations (the reference
# uses the same 4), 120 circuits. On the Kingston noise model: 16 steps = 872 CZ, level 0.78, corr +0.99;
# 8 steps = 440 CZ, level 0.80, corr +0.99. The transpiler needs SWAPs (hub degree 7 on heavy-hex), so the layout
# is chosen by the transpiler and pinned for the run.
TIERS["route1_8q"] = {"backends": ["ibm_kingston"], "n_theta": 6, "grid_points": 4, "folds": (1,), "shots": 800, "n_nuclei": 6, "sample_configs": 4}
TIERS["route1_8q_8steps"] = {**TIERS["route1_8q"], "n_steps": 8}
TIERS["minimal_raw_r3"] = dict(TIERS["minimal_raw_r2"])
TIERS["marrakesh10"] = {**TIERS["marrakesh6"], "n_theta": 10, "layout": [87, 86, 88, 97]}
TIERS["fez_route3_dd_8"] = {k: v for k, v in TIERS["route3_dd_8"].items() if k != "layout"} | {"backends": ["ibm_fez"], "avoid_qubits": [23]}
TIERS["route3_dd_8_r4"] = dict(TIERS["route3_dd_8"])
N_STEPS = 16


@dataclass
class CircuitTag:
    backend: str
    theta_deg: float
    config: int
    grid_index: int
    fold: int
    index_in_job: int
    job_id: str


def params_for(plan: dict[str, Any]) -> Any:
    """The run's Hamiltonian: the default 4-qubit model, or the scaled model of the scaling study with `n_nuclei` nuclei."""
    base = load_params(default_hamiltonian_path())
    n = int(plan.get("n_nuclei", base.n_nuclei))
    if n == base.n_nuclei:
        return base
    from rpbench.benchmarks.run_phase6 import scaled_params
    return scaled_params(base, n)


def configs_for(plan: dict[str, Any], params: Any) -> list[int]:
    """Nuclear configurations of the run: all of them, or `sample_configs` of them (seed 0)."""
    return nuclear_configs(params.n_nuclei, sample=plan.get("sample_configs"), seed=0)


def _idle_window(qc: Any, qubits: list[int], idle_us: float, dd: bool) -> None:
    """Idle every listed qubit for idle_us; with dd, an X-X echo (delay/4, X, delay/2, X, delay/4) of the same length."""
    for q in qubits:
        if dd:
            qc.delay(idle_us / 4, q, unit="us"); qc.x(q); qc.delay(idle_us / 2, q, unit="us"); qc.x(q); qc.delay(idle_us / 4, q, unit="us")
        else:
            qc.delay(idle_us, q, unit="us")


def route3_dd_circuits(params: Any, theta: float, cfg: RouteConfig, config: int, idle_us: float) -> list[Any]:
    """Route 3 with an X-X echo on the system qubits during each ancilla measure+reset window (the scheduler
    overlaps the echo with the measurement, since they act on different qubits). Bits as in route3_circuits."""
    from qiskit import QuantumCircuit
    from rpbench.circuits.encoding import prepare_initial_state
    from rpbench.circuits.routes import _measure_electrons, _no_jump_check, jump_angles, layout_for
    from rpbench.circuits.trotter import hamiltonian_terms, trotter_step
    lay = layout_for("post_selection", params)
    dt = cfg.dt(params)
    a_S, a_T = jump_angles(params, dt)
    terms = hamiltonian_terms(params, theta)
    step = trotter_step(terms, dt, lay, 1, cfg.order)
    half = trotter_step(terms, 0.5 * dt, lay, 1, cfg.order)
    anc = lay.ancillas[0]
    system = [q for q in range(lay.n_qubits) if q != anc]
    out = []
    for j in cfg.grid():
        qc = QuantumCircuit(lay.n_qubits, j + 2, name=f"r3dd_th{theta:.3f}_j{j}_c{config}")
        qc.compose(prepare_initial_state(lay, config), inplace=True)
        if j > 0:
            qc.compose(half, inplace=True)
            for i in range(j):
                _no_jump_check(qc, lay, anc, a_S, a_T)
                qc.barrier()
                qc.measure(anc, i)
                qc.reset(anc)
                _idle_window(qc, system, idle_us, True)
                qc.barrier()
                qc.compose(step if i < j - 1 else half, inplace=True)
        _measure_electrons(qc, lay, j)
        out.append(qc)
    return out


def route1_idle_circuits(params: Any, theta: float, cfg: RouteConfig, config: int, idle_us: float, dd: bool = False) -> list[Any]:
    """Route 1 on the route-3 midpoint schedule with every ancilla check replaced by an idle delay on the
    system qubits: U(dt/2) [delay U(dt)]^(j-1) delay U(dt/2), electrons read in the singlet basis (bits 0, 1).
    Separates 'idle time' from 'mid-circuit measurement' as the cause of a route-3 failure."""
    from qiskit import QuantumCircuit
    from rpbench.circuits.encoding import prepare_initial_state
    from rpbench.circuits.routes import _measure_electrons, layout_for
    from rpbench.circuits.trotter import hamiltonian_terms, trotter_step
    lay = layout_for("haberkorn", params)
    dt = cfg.dt(params)
    terms = hamiltonian_terms(params, theta)
    step = trotter_step(terms, dt, lay, 1, cfg.order)
    half = trotter_step(terms, 0.5 * dt, lay, 1, cfg.order)
    out = []
    for j in cfg.grid():
        qc = QuantumCircuit(lay.n_qubits, 2, name=f"r1idle{'dd' if dd else ''}_th{theta:.3f}_j{j}_c{config}")
        qc.compose(prepare_initial_state(lay, config), inplace=True)
        if j > 0:
            qc.compose(half, inplace=True)
            for i in range(j):
                qc.barrier()
                _idle_window(qc, list(range(lay.n_qubits)), idle_us, dd)
                qc.barrier()
                qc.compose(step if i < j - 1 else half, inplace=True)
        _measure_electrons(qc, lay, 0)
        out.append(qc)
    return out


def _circuits(plan: dict[str, Any], params: Any, theta: float, cfg: RouteConfig, config: int, fold: float) -> list[Any]:
    if route_of(plan) == "post_selection":
        if plan.get("dd"):
            return route3_dd_circuits(params, theta, cfg, config, float(plan["idle_us_per_check"]))
        return route3_circuits(params, theta, cfg, config, int(fold))
    if plan.get("idle_us_per_check"):
        return route1_idle_circuits(params, theta, cfg, config, float(plan["idle_us_per_check"]), bool(plan.get("dd", False)))
    return route1_circuits(params, theta, cfg, config, fold)


def star_layout(backend: Any, n_qubits: int, avoid: list[int]) -> list[int]:
    """Best hub + neighbours layout by reported errors, excluding `avoid`. Virtual order: q0 = S1 (hub,
    coupled to everything), q1 = S2, q2.. = nuclei, then ancillas (route 3) which only need reset/measure."""
    t = backend.target
    two_q = [n for n, props in t.items() if props and all(q is not None and len(q) == 2 for q in props)][0]
    err = {q: t[two_q][q].error for q in t[two_q] if t[two_q][q] is not None and t[two_q][q].error is not None}
    ro = {q[0]: p.error for q, p in t["measure"].items() if p is not None and p.error is not None}
    best: tuple[float, list[int]] | None = None
    for hub in range(backend.num_qubits):
        if hub in avoid or ro.get(hub, 1.0) > 0.05:
            continue
        nbrs = sorted({b for (a, b) in err if a == hub and b not in avoid and ro.get(b, 1.0) <= 0.05}, key=lambda b: err[(hub, b)] + ro[b])
        if len(nbrs) < 3:
            continue
        chosen = nbrs[:3]
        score = ro[hub] + sum(err[(hub, b)] + ro[b] for b in chosen)
        if best is None or score < best[0]:
            best = (score, [hub, *chosen])
    if best is None:
        raise RuntimeError("no suitable star layout")
    layout = best[1]
    if n_qubits > 4:  # ancillas: lowest-readout-error free qubits (connectivity not needed for k_S = k_T)
        extra = sorted((q for q in ro if q not in layout and q not in avoid), key=lambda q: ro[q])[: n_qubits - 4]
        layout += extra
    return layout


def _thetas(n: int) -> np.ndarray:
    return np.deg2rad(np.linspace(0.0, 180.0, n))


def build_plan(tier: str, backends: list[str] | None = None) -> dict[str, Any]:
    t = dict(TIERS[tier])
    if backends:
        t["backends"] = backends
    params = params_for(t)
    n_steps = int(t.get("n_steps", N_STEPS))
    cfg = RouteConfig.for_grid(n_steps, t["grid_points"])
    n_cfg = len(configs_for(t, params))
    circs = _circuits(t, params, 0.7, cfg, 0, 1)
    res = [resources(c) for c in circs]
    per_backend = len(circs) * n_cfg * t["n_theta"] * len(t["folds"])
    shots = t["shots"]
    qpu_s = per_backend * (shots * SEC_PER_SHOT * np.mean([max(1, f) for f in t["folds"]]) + SEC_PER_CIRCUIT)
    return {"tier": tier, "route": route_of(t), **t, "n_steps": n_steps, "measure_every": cfg.measure_every, "hamiltonian": default_hamiltonian_path().name,
            "circuits_per_backend": per_backend, "shots_per_backend": per_backend * shots,
            "max_two_qubit_gates_unfolded": max(r["two_qubit_gates"] for r in res), "max_depth_unfolded": max(r["depth"] for r in res),
            "est_qpu_seconds_per_backend": float(qpu_s), "est_qpu_minutes_total": float(qpu_s * len(t["backends"]) / 60),
            "est_usd_payg_total": float(qpu_s * len(t["backends"]) / 60 * USD_PER_MIN_PAYG),
            "fits_open_plan": bool(qpu_s * len(t["backends"]) / 60 <= FREE_MIN_PER_MONTH),
            "cost_model": {"sec_per_shot": SEC_PER_SHOT, "sec_per_circuit": SEC_PER_CIRCUIT, "usd_per_min_payg": USD_PER_MIN_PAYG}}


def render_plan(plans: list[dict[str, Any]]) -> str:
    lines = ["| tier | backends | route | theta pts | grid | folds | shots | circuits/backend | max CX (x fold) | est. QPU min total | est. USD pay-as-you-go | fits Open Plan (10 min/mo) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in plans:
        lines.append(f"| {p['tier']} | {', '.join(p['backends'])} | {p['route']} | {p['n_theta']} | {p['grid_points']} | {p['folds']} | {p['shots']} | "
                     f"{p['circuits_per_backend']} | {p['max_two_qubit_gates_unfolded']} x{max(p['folds'])} | {p['est_qpu_minutes_total']:.1f} | "
                     f"{p['est_usd_payg_total']:.0f} | {'yes' if p['fits_open_plan'] else 'no'} |")
    lines += ["", f"Cost model (assumptions, check them against your account): {SEC_PER_SHOT * 1e3:.2f} ms per shot (scaled by fold), "
              f"{SEC_PER_CIRCUIT} s per circuit, {USD_PER_MIN_PAYG} USD/min pay-as-you-go."]
    return "\n".join(lines) + "\n"


def cmd_plan(a: argparse.Namespace) -> int:
    print(render_plan([build_plan(t) for t in TIERS] if a.tier == "all" else [build_plan(a.tier, a.backends)]))
    return 0


def _service() -> Any:
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService()


def cmd_status(a: argparse.Namespace) -> int:
    try:
        svc = _service()
    except Exception as e:  # no credentials
        print(f"no IBM credentials available: {e}")
        return 1
    for b in svc.backends():
        try:
            st = b.status()
            print(f"{b.name:18s} qubits={b.num_qubits:4d} operational={st.operational} queue={st.pending_jobs}")
        except Exception as e:
            print(f"{b.name}: {e}")
    for jf in pending_files():
        jobs = json.loads(jf.read_text())
        for jid in sorted({t["job_id"] for t in jobs["tags"]}):
            try:
                print(jid, svc.job(jid).status())
            except Exception as e:
                print(jid, e)
    return 0


def cmd_submit(a: argparse.Namespace) -> int:
    plan = build_plan(a.tier, a.backends)
    if not a.confirm:
        print(render_plan([plan]) + "\nNothing submitted. This uses QPU time on your account; repeat with --confirm to submit.")
        return 1
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import Batch, SamplerV2
    svc = _service()
    params = params_for(plan)
    cfg = RouteConfig.for_grid(int(plan.get("n_steps", N_STEPS)), plan["grid_points"])
    thetas = _thetas(plan["n_theta"])
    cfgs = configs_for(plan, params)
    PENDING.mkdir(parents=True, exist_ok=True)
    for bname in plan["backends"]:
        tags: list[dict[str, Any]] = []
        jf = jobs_file(a.tier, bname)
        if jf.exists():
            raise FileExistsError(f"{jf} exists: this tier was already submitted on {bname}")
        if f"{bname}__{a.tier}" in run_keys():
            raise FileExistsError(f"{bname}__{a.tier} is already in data/hardware; add a tier with a new name to repeat it")
        backend = svc.backend(bname)
        # Pin ONE physical layout for every circuit of the run. Without this the transpiler gave the
        # zero-step circuit (no 2q gates) a different layout than the deep circuits, and on ibm_kingston
        # that put the t=0 point on a qubit reading |0> as 1 ~72 % of the time (2026-10-25 run).
        probe = _circuits(plan, params, float(thetas[0]), cfg, 0, max(plan["folds"]))[-1]
        avoid = list(plan.get("avoid_qubits", []))
        if plan.get("layout"):
            phys = list(plan["layout"])[: probe.num_qubits]
        elif avoid or route_of(plan) != "haberkorn":
            phys = star_layout(backend, probe.num_qubits, avoid)
        else:
            pm0 = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
            layout = pm0.run(probe).layout
            phys = [layout.final_index_layout()[i] for i in range(probe.num_qubits)]
        print(f"[{bname}] pinned layout (virtual -> physical): {phys} (avoid {avoid})", flush=True)
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0, initial_layout=phys)
        circs, meta = [], []
        for th in thetas:
            for c in cfgs:
                for fold in plan["folds"]:
                    for j, qc in zip(cfg.grid(), _circuits(plan, params, float(th), cfg, c, fold)):
                        circs.append(qc)
                        meta.append((float(np.rad2deg(th)), c, j, fold))
        tqcs = pm.run(circs)
        chunk = a.chunk
        with Batch(backend=backend) as batch:
            sampler = SamplerV2(mode=batch)
            for s in range(0, len(tqcs), chunk):
                job = sampler.run(tqcs[s:s + chunk], shots=plan["shots"])
                for i, m in enumerate(meta[s:s + chunk]):
                    tags.append(asdict(CircuitTag(bname, m[0], m[1], m[2], m[3], i, job.job_id())))
                print(f"[{bname}] submitted job {job.job_id()} with {len(tqcs[s:s + chunk])} circuits", flush=True)
                jf.write_text(json.dumps({"plan": {**plan, "backends": [bname]}, "tags": tags, "submitted_at": time.time()}, indent=2, default=str))
        print(f"[{bname}] {len(tags)} circuits in {len({t['job_id'] for t in tags})} jobs; tags in {jf}")
    return 0


def counts_from(pub_result: Any) -> dict[str, int]:
    data = pub_result.data
    reg = getattr(data, "c", None) or next(iter(vars(data).values()))
    return reg.get_counts()


def cmd_retrieve(a: argparse.Namespace) -> int:
    """Download the counts and circuits of every finished run into data/hardware/."""
    files = pending_files()
    if not files:
        print("nothing pending"); return 0
    svc = _service()
    for jf in files:
        run = json.loads(jf.read_text())
        plan, tags = run["plan"], run["tags"]
        key = f"{plan['backends'][0]}__{plan['tier']}"
        jobs, counts, circs = [], {}, {}
        for jid in dict.fromkeys(t["job_id"] for t in tags):
            job = svc.job(jid)
            if "DONE" not in str(job.status()).upper():
                print(f"{key}: job {jid} is {job.status()}; skipping this run"); break
            counts[jid] = [counts_from(r) for r in job.result()]
            circs[jid] = [pub[0] for pub in job.inputs["pubs"]]
            jobs.append({"job_id": jid, "created_utc": job.metrics()["timestamps"]["created"]})
        else:
            recs = [{k: t[k] for k in ("theta_deg", "config", "grid_index", "fold", "job_id", "index_in_job")}
                    | {"counts": counts[t["job_id"]][t["index_in_job"]]} for t in tags]
            when = dt.datetime.fromtimestamp(run["submitted_at"], dt.timezone.utc).isoformat(timespec="seconds")
            print(f"{key}: stored {save_run(key, plan, recs, [circs[t['job_id']][t['index_in_job']] for t in tags], when, jobs)}")
            jf.unlink()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--tier", default="all", choices=["all", *TIERS]); p.add_argument("--backends", nargs="*")
    s = sub.add_parser("submit"); s.add_argument("--tier", required=True, choices=list(TIERS)); s.add_argument("--backends", nargs="*"); s.add_argument("--chunk", type=int, default=200)
    s.add_argument("--confirm", action="store_true", help="really submit; uses QPU time on your account")
    sub.add_parser("retrieve")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "submit": cmd_submit, "retrieve": cmd_retrieve, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
