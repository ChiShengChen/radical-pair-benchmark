"""IBM device noise models via qiskit_ibm_runtime fake backends (offline calibration snapshots)."""
from __future__ import annotations

from typing import Any

import numpy as np
from qiskit_ibm_runtime import fake_provider

from rpbench.circuits.simulate import Backend

DEFAULT_DEVICES = ("Sherbrooke", "Torino")  # Eagle r3 (ecr) and Heron r1 (cz)


def fake_backend(name: str) -> Any:
    cls = getattr(fake_provider, f"Fake{name}", None)
    if cls is None:
        raise ValueError(f"no fake backend named Fake{name}; available: "
                         + ", ".join(sorted(n[4:] for n in dir(fake_provider) if n.startswith("Fake") and n[4:5].isupper())))
    return cls()


def device_backend(name: str, seed: int = 0) -> Backend:
    return Backend(fake=fake_backend(name), seed=seed)


def two_qubit_gate_names(backend: Any) -> list[str]:
    return [name for name, props in backend.target.items()
            if props and all(q is not None and len(q) == 2 for q in props)]


def two_qubit_errors(backend: Any) -> dict[tuple[str, tuple[int, ...]], float]:
    out = {}
    for name in two_qubit_gate_names(backend):
        for qubits, inst_props in backend.target[name].items():
            if inst_props is not None and inst_props.error is not None:
                out[(name, tuple(qubits))] = float(inst_props.error)
    if not out:
        raise RuntimeError(f"backend {backend.name} reports no 2q gate errors")
    return out


def mean_two_qubit_error(backend: Any) -> float:
    """Median reported 2-qubit gate infidelity (the mean is dominated by uncalibrated pairs at error 1)."""
    return float(np.median(list(two_qubit_errors(backend).values())))


def two_qubit_error_for_circuit(backend: Any, tqc: Any) -> float:
    """Mean reported infidelity of the (gate, pair) instances a device-transpiled circuit uses.
    This is the 'learned' noise strength PEC inverts."""
    table = two_qubit_errors(backend)
    errs = []
    for inst in tqc.data:
        if len(inst.qubits) == 2 and inst.operation.name in {k[0] for k in table}:
            q = tuple(tqc.find_bit(b).index for b in inst.qubits)
            e = table.get((inst.operation.name, q))
            if e is not None:
                errs.append(e)
    return float(np.mean(errs)) if errs else mean_two_qubit_error(backend)


def mean_readout_error(backend: Any) -> float:
    errs = [p.error for _, p in backend.target["measure"].items() if p is not None and p.error is not None]
    return float(np.mean(errs)) if errs else float("nan")


def device_summary(backend: Any) -> dict[str, Any]:
    return {"name": backend.name, "n_qubits": backend.num_qubits, "two_qubit_gates": two_qubit_gate_names(backend),
            "median_two_qubit_error": mean_two_qubit_error(backend), "mean_readout_error": mean_readout_error(backend)}
