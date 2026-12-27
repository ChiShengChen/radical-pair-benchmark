"""Standard Clifford randomised benchmarking on the qubits of a hardware run, the same day.

IBM's calibration snapshot says how good the qubits were some hours before a run. This script measures 1Q and 2Q RB on the physical qubits of a run so the
comparison is same-day and same-qubits, with its own error bars. It is deliberately minimal (no
qiskit-experiments dependency): random 1Q / 2Q Cliffords with a barrier after each, the inverse Clifford at
the end, survival probability of the all-zero outcome fitted to A alpha^m + B, error per Clifford
EPC = (1 - alpha)(1 - 2^-n).

    python -m rpbench.hardware.rb_same_day plan
    python -m rpbench.hardware.rb_same_day dry-run            # noise-free Aer: survival == 1 for every circuit
    python -m rpbench.hardware.rb_same_day submit --confirm   # one Sampler job on your account
    python -m rpbench.hardware.rb_same_day retrieve           # fit, write results/phase5/analysis/rb_same_day*.{json,md}

Default target (measured 2026-11-23): the route-3 / idle-control qubits of ibm_kingston, 67/68/57/66 (+ ancilla 59 for 1Q RB),
edges 57-67, 66-67, 67-68. 1Q RB is run simultaneously on the five qubits; 2Q RB per edge sequentially.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, random_clifford

from rpbench.hardware.dataset import DATA
from rpbench.hardware.run_hardware import _service
from rpbench.results import RESULTS_ROOT

A = RESULTS_ROOT / "phase5" / "analysis"
PLAN: dict[str, Any] = {
    "tier": "rb_same_day", "backend": "ibm_kingston", "qubits_1q": [67, 68, 57, 66, 59], "edges": [[57, 67], [66, 67], [67, 68]],
    "lengths_1q": [1, 8, 32, 96, 192], "lengths_2q": [1, 4, 12, 32, 64], "seeds_1q": 3, "seeds_2q": 4, "shots": 500,
    "compared_runs": ["ibm_kingston__route1_r3layout", "ibm_kingston__route1_idle", "ibm_kingston__route3_raw", "ibm_kingston__route3_rerun",
                      "ibm_kingston__route1_idle_dd", "ibm_kingston__route3_dd", "ibm_kingston__route3_dd_8", "ibm_kingston__route3_dd_8_r2", "ibm_kingston__route3_dd_8_r3"],
}


TARGETS: dict[str, dict[str, Any]] = {
    "kingston_idle": {},
    # the kingston pinned-layout (PASS) qubits (defined, not run)
    "kingston_pass": {"tier": "rb_kingston_pass", "backend": "ibm_kingston", "qubits_1q": [122, 123, 124, 136], "edges": [[122, 123], [123, 124], [123, 136]],
                      "compared_runs": ["ibm_kingston__minimal_raw", "ibm_kingston__minimal_raw_r2", "ibm_kingston__minimal_raw_r3"]},
    # third device, same qubits as the marrakesh6 run (pinned by its transpiler layout): star around 87
    "marrakesh6": {"tier": "rb_marrakesh6", "backend": "ibm_marrakesh", "qubits_1q": [87, 86, 88, 97], "edges": [[86, 87], [87, 88], [87, 97]],
                   "compared_runs": ["ibm_marrakesh__marrakesh6"]},
}


def select(target: str) -> None:
    PLAN.update(TARGETS[target])


def jobs_file() -> Path:
    return DATA / "rb" / f"jobs_{PLAN['tier']}_{PLAN['backend']}.json"


def rb_sequence(n: int, m: int, rng: np.random.Generator) -> QuantumCircuit:
    """m random n-qubit Cliffords, each followed by a barrier, then the inverse; measure all."""
    qc = QuantumCircuit(n, n)
    total = Clifford(QuantumCircuit(n))
    for _ in range(m):
        c = random_clifford(n, seed=int(rng.integers(2**31)))
        qc.compose(c.to_circuit(), inplace=True); qc.barrier()
        total = total.compose(c)
    qc.compose(total.adjoint().to_circuit(), inplace=True)
    qc.barrier(); qc.measure(range(n), range(n))
    return qc


def build_circuits(seed: int = 0) -> tuple[list[QuantumCircuit], list[dict[str, Any]], list[list[int]]]:
    """(virtual circuits, meta, physical layout per circuit)."""
    rng = np.random.default_rng(seed)
    circs, meta, layouts = [], [], []
    q1 = PLAN["qubits_1q"]
    for s in range(PLAN["seeds_1q"]):
        for m in PLAN["lengths_1q"]:
            qc = QuantumCircuit(len(q1), len(q1))
            for i in range(len(q1)):
                seq = rb_sequence(1, m, rng)
                qc.compose(seq.remove_final_measurements(inplace=False), qubits=[i], inplace=True)
            qc.measure(range(len(q1)), range(len(q1)))
            circs.append(qc); meta.append({"kind": "1q", "length": m, "seed": s, "qubits": q1}); layouts.append(list(q1))
    for e in PLAN["edges"]:
        for s in range(PLAN["seeds_2q"]):
            for m in PLAN["lengths_2q"]:
                circs.append(rb_sequence(2, m, rng)); meta.append({"kind": "2q", "length": m, "seed": s, "qubits": e}); layouts.append(list(e))
    return circs, meta, layouts


def cmd_plan(a: argparse.Namespace) -> int:
    circs, meta, _ = build_circuits()
    print(json.dumps({**PLAN, "n_circuits": len(circs), "n_1q": sum(m["kind"] == "1q" for m in meta), "n_2q": sum(m["kind"] == "2q" for m in meta),
                      "est_qpu_s": round(0.25 * len(circs))}, indent=2))
    return 0


def cmd_dry_run(a: argparse.Namespace) -> int:
    from qiskit_aer import AerSimulator
    circs, meta, _ = build_circuits()
    res = AerSimulator(seed_simulator=0).run(circs, shots=200).result()
    worst = 1.0
    for i, m in enumerate(meta):
        c = res.get_counts(i); p0 = c.get("0" * len(m["qubits"]), 0) / sum(c.values())
        worst = min(worst, p0)
    print(f"{len(circs)} circuits; noise-free survival min = {worst:.3f} -> {'OK' if worst == 1.0 else 'INVERSE WRONG'}")
    return 0 if worst == 1.0 else 1


def cmd_submit(a: argparse.Namespace) -> int:
    if not a.confirm:
        print("Nothing submitted. This uses QPU time on your account; repeat with --confirm to submit."); return 1
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import Batch, SamplerV2
    jf = jobs_file()
    if jf.exists():
        raise FileExistsError(f"{jf} exists")
    svc = _service(); backend = svc.backend(PLAN["backend"])
    circs, meta, layouts = build_circuits()
    tqcs = []
    for qc, lay in zip(circs, layouts):
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0, initial_layout=lay)
        tqcs.append(pm.run(qc))
    for m, t in zip(meta, tqcs):
        m["cz"] = int(t.count_ops().get("cz", 0))
    props = backend.properties()
    snap = {"last_update": props.last_update_date.isoformat(),
            "readout_error": {str(q): props.readout_error(q) for q in PLAN["qubits_1q"]},
            "cz_error": {f"{x}-{y}": props.gate_error("cz", [x, y]) for x, y in PLAN["edges"]},
            "sx_error": {str(q): props.gate_error("sx", q) for q in PLAN["qubits_1q"]}}
    with Batch(backend=backend) as batch:
        job = SamplerV2(mode=batch).run(tqcs, shots=PLAN["shots"])
        tags = [{**m, "index_in_job": i, "job_id": job.job_id()} for i, m in enumerate(meta)]
        jf.write_text(json.dumps({"plan": PLAN, "tags": tags, "calibration_at_submit": snap, "submitted_at": time.time()}, indent=2, default=str))
        print(f"submitted {job.job_id()} with {len(tqcs)} circuits; tags in {jf}", flush=True)
    return 0


def _fit(ms: np.ndarray, ps: np.ndarray, n: int) -> dict[str, float]:
    """A alpha^m + B with B fixed at 2^-n: with sequences this short (survival still above 0.8 at the longest
    length) a free B is degenerate with alpha, and the bounded three-parameter fit lands on B ~ 0.96."""
    from scipy.optimize import curve_fit
    B = 2.0**-n
    f = lambda m, Aa, al: Aa * al**m + B  # noqa: E731
    popt, pcov = curve_fit(f, ms, ps, p0=[ps[0] - B, 0.999], bounds=([0, 0], [1, 1]), maxfev=20000)
    al, sal = float(popt[1]), float(np.sqrt(pcov[1, 1]))
    scale = 1 - B
    return {"alpha": al, "alpha_sd": sal, "EPC": scale * (1 - al), "EPC_sd": scale * sal, "A": float(popt[0]), "B": B}


def cmd_retrieve(a: argparse.Namespace) -> int:
    run = json.loads(jobs_file().read_text()); tags = run["tags"]
    svc = _service(); job = svc.job(tags[0]["job_id"])
    st = str(job.status())
    if "DONE" not in st.upper():
        print(f"job {tags[0]['job_id']} is {st}"); return 1
    res = job.result()
    pubs = job.inputs["pubs"]  # the submitted ISA circuits: gate counts per circuit
    for t in tags:
        ops = pubs[t["index_in_job"]][0].count_ops() if isinstance(pubs[t["index_in_job"]], (list, tuple)) else pubs[t["index_in_job"]].count_ops()
        t["cz"] = int(ops.get("cz", 0)); t["sx"] = int(ops.get("sx", 0)) + int(ops.get("x", 0))
    out: dict[str, Any] = {"job_id": tags[0]["job_id"], "usage_s": job.usage(), "calibration_at_submit": run["calibration_at_submit"], "1q": {}, "2q": {}}
    # 1q: survival per qubit from the simultaneous circuits
    surv: dict[str, dict[int, list[tuple[float, float]]]] = {}  # (survival, gates per circuit)
    for t in tags:
        data = res[t["index_in_job"]].data
        reg = getattr(data, "c", None) or next(iter(vars(data).values()))
        counts = reg.get_counts(); tot = sum(counts.values())
        if t["kind"] == "1q":
            for i, q in enumerate(t["qubits"]):
                p = sum(v for k, v in counts.items() if k[len(k) - 1 - i] == "0") / tot
                surv.setdefault(f"q{q}", {}).setdefault(t["length"], []).append((p, t["sx"] / len(t["qubits"])))
        else:
            p = counts.get("00", 0) / tot
            surv.setdefault(f"{t['qubits'][0]}-{t['qubits'][1]}", {}).setdefault(t["length"], []).append((p, t["cz"]))
    lines = [f"# Same-day randomised benchmarking on {PLAN['backend']} {PLAN['qubits_1q']}", "",
             f"{PLAN['backend']}, job {out['job_id']}, usage {out['usage_s']} s; calibration snapshot at submit: {run['calibration_at_submit']['last_update']}", "",
             "| target | kind | alpha | EPC | gates/Clifford | per-gate error (RB) | calibration error | survival at longest length |", "|---|---|---|---|---|---|---|---|"]
    for key, d in surv.items():
        n = 1 if key.startswith("q") else 2
        ms = np.array(sorted(d)); ps = np.array([np.mean([x[0] for x in d[m]]) for m in ms])
        fit = _fit(ms, ps, n)
        gates_per_cliff = float(np.mean([x[1] for m in ms for x in d[m]]) / np.mean([m for m in ms for _ in d[m]]))
        if n == 1:
            per_gate = fit["EPC"] / gates_per_cliff  # rz is virtual: error per sx/x pulse
            cal = run["calibration_at_submit"]["sx_error"][key[1:]]
            fit.update({"sx_per_clifford": gates_per_cliff, "per_sx_error_est": per_gate, "calibration_sx_error": cal})
            out["1q"][key] = {**fit, "lengths": ms.tolist(), "survival": ps.tolist()}
        else:
            cz_per_cliff = gates_per_cliff
            per_gate = fit["EPC"] / cz_per_cliff
            cal = run["calibration_at_submit"]["cz_error"][key]
            fit.update({"cz_per_clifford": cz_per_cliff, "per_cz_error_est": per_gate, "calibration_cz_error": cal})
            out["2q"][key] = {**fit, "lengths": ms.tolist(), "survival": ps.tolist()}
        lines.append(f"| {key} | {n}q | {fit['alpha']:.5f} +/- {fit['alpha_sd']:.5f} | {fit['EPC']:.5f} +/- {fit['EPC_sd']:.5f} | {gates_per_cliff:.2f} | {per_gate:.5f} | {cal:.5f} | {ps[-1]:.3f} (m={int(ms[-1])}) |")
    A.mkdir(parents=True, exist_ok=True)
    suffix = "" if PLAN["tier"] == "rb_same_day" else "_" + PLAN["tier"]
    (A / f"rb_same_day{suffix}.json").write_text(json.dumps(out, indent=2, default=str))
    (A / f"rb_same_day{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "dry-run", "submit", "retrieve"):
        sp = sub.add_parser(name); sp.add_argument("--target", default="kingston_idle", choices=list(TARGETS))
        if name == "submit":
            sp.add_argument("--confirm", action="store_true", help="really submit; uses QPU time on your account")
    a = ap.parse_args(argv)
    select(a.target)
    return {"plan": cmd_plan, "dry-run": cmd_dry_run, "submit": cmd_submit, "retrieve": cmd_retrieve}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
