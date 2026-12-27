"""Single-qubit gate-error accumulation test: N sx pulses (N multiple of 4 = identity) on the hub qubit
and on a control qubit, read in Z and X. A coherent sx error accumulates as a rotation growing with N.

    python -m rpbench.hardware.sx_test submit --confirm [--backend ibm_fez] [--qubits 23 22]
    python -m rpbench.hardware.sx_test retrieve
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from rpbench.hardware.dataset import DATA
from rpbench.results import RESULTS_ROOT

JOBS = DATA / "qubit_tests" / "sx_test_jobs.json"
OUT = RESULTS_ROOT / "phase5" / "sx_test"
N_LIST = [0, 4, 16, 64, 256, 1024]


def cmd_submit(a: argparse.Namespace) -> int:
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    if not a.confirm:
        print("Nothing submitted. This uses QPU time on your account; repeat with --confirm to submit."); return 1
    svc = QiskitRuntimeService(); backend = svc.backend(a.backend)
    circs, meta = [], []
    for qi, q in enumerate(a.qubits):
        for N in N_LIST:
            for basis in ("Z", "X"):
                qc = QuantumCircuit(len(a.qubits), 1)
                for _ in range(N):
                    qc.sx(qi)
                qc.barrier()
                if basis == "X":
                    qc.h(qi)
                qc.measure(qi, 0)
                circs.append(qc); meta.append({"qubit": q, "N": N, "basis": basis})
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend, initial_layout=list(a.qubits), seed_transpiler=0)
    job = SamplerV2(mode=backend).run(pm.run(circs), shots=a.shots)
    JOBS.parent.mkdir(parents=True, exist_ok=True)
    JOBS.write_text(json.dumps({"backend": a.backend, "job_id": job.job_id(), "shots": a.shots, "meta": meta}, indent=2))
    print(f"submitted {job.job_id()} ({len(circs)} circuits, {a.shots} shots) on {a.backend}")
    return 0


def cmd_retrieve(a: argparse.Namespace) -> int:
    from qiskit_ibm_runtime import QiskitRuntimeService
    jobs = json.loads(JOBS.read_text())
    job = QiskitRuntimeService().job(jobs["job_id"])
    st = str(job.status())
    if "DONE" not in st.upper():
        print("status:", st); return 2
    res = job.result()
    p1 = {}
    for i, m in enumerate(jobs["meta"]):
        d = res[i].data; reg = getattr(d, "c", None) or next(iter(vars(d).values())); c = reg.get_counts()
        p1[(m["qubit"], m["N"], m["basis"])] = c.get("1", 0) / sum(c.values())
    qubits = sorted({m["qubit"] for m in jobs["meta"]})
    lines = [f"# sx accumulation test on {jobs['backend']}", "", "| qubit | N sx | <Z> | <X> |", "|---|---|---|---|"]
    for q in qubits:
        for N in N_LIST:
            lines.append(f"| {q} | {N} | {1 - 2 * p1[(q, N, 'Z')]:+.3f} | {1 - 2 * p1[(q, N, 'X')]:+.3f} |")
    lines += ["", "A coherent sx error eps per pulse rotates |0> by ~N*eps: <Z> = cos(N eps) up to decoherence; a purely",
              "incoherent error only shrinks the Bloch vector monotonically. Compare the hub qubit with the control."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.md").write_text("\n".join(lines) + "\n")
    (OUT / "result.json").write_text(json.dumps({f"{q}_{N}_{b}": v for (q, N, b), v in p1.items()}, indent=2))
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit"); s.add_argument("--backend", default="ibm_fez"); s.add_argument("--qubits", nargs="+", type=int, default=[23, 22]); s.add_argument("--shots", type=int, default=2000)
    s.add_argument("--confirm", action="store_true", help="really submit; uses QPU time on your account")
    sub.add_parser("retrieve")
    a = ap.parse_args(argv)
    return {"submit": cmd_submit, "retrieve": cmd_retrieve}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
