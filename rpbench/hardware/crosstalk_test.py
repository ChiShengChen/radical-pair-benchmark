"""Direct test of the X-on-S1 hypothesis on ibm_fez: idle the hub qubit (23) while its three CZ
neighbours (16, 22, 24) are driven with N sx pulses, then read the hub in the Z, X and Y bases.
Control: same wall time with the neighbours idle (delay). An accumulated coherent rotation shows up as
an N-dependent, oscillating population that is absent in the control; pure T1/T2 shows up in both.

    python -m rpbench.hardware.crosstalk_test submit --confirm [--backend ibm_fez] [--shots 2000]
    python -m rpbench.hardware.crosstalk_test retrieve
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from rpbench.hardware.dataset import DATA
from rpbench.results import RESULTS_ROOT

JOBS = DATA / "qubit_tests" / "crosstalk_jobs.json"
OUT = RESULTS_ROOT / "phase5" / "crosstalk"
HUB, NEIGHBOURS = 23, [16, 22, 24]
N_LIST = [0, 64, 128, 256, 512]
MODES = ("drive", "idle")
BASES = ("Z", "X", "Y")


def circuits(sx_ns: float) -> tuple[list[QuantumCircuit], list[dict]]:
    out, meta = [], []
    for N in N_LIST:
        for mode in MODES:
            for basis in BASES:
                qc = QuantumCircuit(4, 1)
                if mode == "drive":
                    for _ in range(N):
                        for v in (1, 2, 3):
                            qc.sx(v)
                        qc.barrier()
                elif N > 0:
                    qc.delay(int(round(N * sx_ns)), 0, unit="ns")
                    qc.barrier()
                if basis == "X":
                    qc.h(0)
                elif basis == "Y":
                    qc.sdg(0); qc.h(0)
                qc.measure(0, 0)
                out.append(qc); meta.append({"N": N, "mode": mode, "basis": basis})
    return out, meta


def cmd_submit(a: argparse.Namespace) -> int:
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    if not a.confirm:
        print("Nothing submitted. This uses QPU time on your account; repeat with --confirm to submit."); return 1
    svc = QiskitRuntimeService(); backend = svc.backend(a.backend)
    sx_ns = backend.target["sx"][(NEIGHBOURS[0],)].duration * 1e9
    circs, meta = circuits(sx_ns)
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend, initial_layout=[HUB, *NEIGHBOURS], seed_transpiler=0)
    tqcs = pm.run(circs)
    sampler = SamplerV2(mode=backend)
    job = sampler.run(tqcs, shots=a.shots)
    JOBS.parent.mkdir(parents=True, exist_ok=True)
    JOBS.write_text(json.dumps({"backend": a.backend, "job_id": job.job_id(), "shots": a.shots, "meta": meta, "sx_ns": sx_ns}, indent=2))
    print(f"submitted {job.job_id()} ({len(tqcs)} circuits, {a.shots} shots) on {a.backend}")
    return 0


def cmd_retrieve(a: argparse.Namespace) -> int:
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService()
    jobs = json.loads(JOBS.read_text())
    job = svc.job(jobs["job_id"])
    st = str(job.status())
    if "DONE" not in st.upper():
        print("status:", st); return 2
    res = job.result()
    p1 = {}
    for i, m in enumerate(jobs["meta"]):
        d = res[i].data; reg = getattr(d, "c", None) or next(iter(vars(d).values())); counts = reg.get_counts()
        tot = sum(counts.values()); p1[(m["N"], m["mode"], m["basis"])] = counts.get("1", 0) / tot
    lines = ["# Crosstalk test on ibm_fez hub qubit 23 (neighbours 16, 22, 24 driven with N sx each)", "",
             "Expectation values of the hub after preparation in |0>: <Z> = 1 - 2 p1(Z), <X> = 1 - 2 p1(X), <Y> = 1 - 2 p1(Y).", "",
             "| N | mode | <Z> | <X> | <Y> | Bloch length |", "|---|---|---|---|---|---|"]
    table = {}
    for N in N_LIST:
        for mode in MODES:
            z, x, y = (1 - 2 * p1[(N, mode, b)] for b in BASES)
            table[(N, mode)] = (z, x, y)
            lines.append(f"| {N} | {mode} | {z:+.3f} | {x:+.3f} | {y:+.3f} | {np.sqrt(z*z+x*x+y*y):.3f} |")
    # verdict: drive-induced rotation = deviation of <Z> under drive beyond the idle control, at the same N
    dev = [abs(table[(N, 'drive')][0] - table[(N, 'idle')][0]) for N in N_LIST]
    sigma = 2 / np.sqrt(jobs["shots"])
    lines += ["", f"max |<Z>_drive - <Z>_idle| over N = {max(dev):.3f} (shot noise sigma ~ {sigma:.3f} per value)",
              "A rotation about an axis in the xy plane tilts <Z> away from 1 and produces <X>/<Y> components that grow with N only in the drive rows."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.md").write_text("\n".join(lines) + "\n")
    (OUT / "result.json").write_text(json.dumps({f"{N}_{mode}": table[(N, mode)] for N in N_LIST for mode in MODES}, indent=2))
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit"); s.add_argument("--backend", default="ibm_fez"); s.add_argument("--shots", type=int, default=2000)
    s.add_argument("--confirm", action="store_true", help="really submit; uses QPU time on your account")
    sub.add_parser("retrieve")
    a = ap.parse_args(argv)
    return {"submit": cmd_submit, "retrieve": cmd_retrieve}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
