"""First- and second-order Suzuki-Trotter circuits for H(theta) from its 2-local Pauli decomposition.

exp(-i c P dt) = R_P(2 c dt) with R_P(phi) = exp(-i phi/2 P), so every term is one RX/RZ
or one RXX/RYY/RZZ gate. The term order is the order of ``classical.spin_ops.pauli_terms``
(Zeeman, hyperfine, exchange/dipolar) and is shared with the numpy engine.

``fold`` (odd integer) implements global unitary folding U -> U (U^dag U)^((fold-1)/2) for
zero-noise extrapolation; the ideal action is unchanged.
"""
from __future__ import annotations

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RXGate, RXXGate, RYGate, RYYGate, RZGate, RZZGate

from rpbench.circuits.encoding import QubitLayout
from rpbench.classical.spin_ops import PauliTerm, pauli_terms
from rpbench.params import RadicalPairParams

_ONE = {"X": RXGate, "Y": RYGate, "Z": RZGate}
_TWO = {"X": RXXGate, "Y": RYYGate, "Z": RZZGate}


def _support(label: str) -> list[tuple[int, str]]:
    n = len(label)
    return [(n - 1 - i, ch) for i, ch in enumerate(label) if ch != "I"]


def append_term_rotation(qc: QuantumCircuit, label: str, angle: float) -> None:
    sup = _support(label)
    if len(sup) == 1:
        (q, p), = sup
        qc.append(_ONE[p](angle), [q])
    elif len(sup) == 2:
        (q1, p1), (q2, p2) = sup
        if p1 != p2:
            raise NotImplementedError("mixed two-qubit Pauli terms do not occur in this Hamiltonian")
        qc.append(_TWO[p1](angle), [q1, q2])
    else:
        raise ValueError(f"term {label} is not 2-local")


def trotter_step(terms: list[PauliTerm], dt: float, layout: QubitLayout, fold: int = 1, order: int = 1) -> QuantumCircuit:
    """One Trotter step on layout.n_qubits qubits (ancillas idle).
    order 1: prod_i exp(-i c_i P_i dt);  order 2 (Strang): forward half-steps then reversed half-steps,
    error O(dt^3) per step. The last forward and first reversed rotation act on the same term and are
    merged into one full rotation, so order 2 costs 2m - 1 rotations for m terms."""
    if fold < 1 or fold % 2 == 0:
        raise ValueError("fold must be an odd positive integer")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    step = QuantumCircuit(layout.n_qubits, name=f"trotter{order}_dt={dt:.4g}")
    if order == 1:
        for lbl, c in terms:
            append_term_rotation(step, lbl, 2.0 * c * dt)
    else:
        for lbl, c in terms[:-1]:
            append_term_rotation(step, lbl, c * dt)
        lbl, c = terms[-1]
        append_term_rotation(step, lbl, 2.0 * c * dt)
        for lbl, c in reversed(terms[:-1]):
            append_term_rotation(step, lbl, c * dt)
    if fold == 1:
        return step
    folded = step.copy()
    for _ in range((fold - 1) // 2):
        folded.barrier()  # barriers stop the transpiler from cancelling U^dag U
        folded.compose(step.inverse(), inplace=True)
        folded.barrier()
        folded.compose(step, inplace=True)
    return folded


def hamiltonian_terms(params: RadicalPairParams, theta: float) -> list[PauliTerm]:
    return pauli_terms(params, theta)


def trotter_circuit(params: RadicalPairParams, theta: float, t: float, n_steps: int, layout: QubitLayout, fold: int = 1, order: int = 1) -> QuantumCircuit:
    """U_Trotter(t) = step(dt)^n_steps, dt = t / n_steps, as a bare circuit (no state prep)."""
    qc = QuantumCircuit(layout.n_qubits)
    if n_steps == 0:
        return qc
    step = trotter_step(hamiltonian_terms(params, theta), t / n_steps, layout, fold, order)
    for _ in range(n_steps):
        qc.compose(step, inplace=True)
    return qc


BASIS_GATES = ["rz", "sx", "x", "cx"]


def resources(qc: QuantumCircuit, basis_gates: list[str] | None = None) -> dict[str, int]:
    """Gate resources after transpiling to a CX basis (no coupling map -> all-to-all)."""
    tqc = transpile(qc, basis_gates=basis_gates or BASIS_GATES, optimization_level=1, seed_transpiler=0)
    ops = tqc.count_ops()
    two_q = sum(v for k, v in ops.items() if k in ("cx", "ecr", "cz", "rzz"))
    return {"depth": tqc.depth(), "two_qubit_gates": int(two_q),
            "single_qubit_gates": int(sum(v for k, v in ops.items() if k in ("rz", "sx", "x"))),
            "measurements": int(ops.get("measure", 0)), "resets": int(ops.get("reset", 0)),
            "n_qubits": qc.num_qubits}
