"""Spin operators and the Pauli decomposition of the radical-pair Hamiltonian.

Qubit convention (Qiskit little-endian everywhere in this repo):
  qubit 0 -> electron S1, qubit 1 -> electron S2, qubits 2.. -> nuclei in YAML order.
A Pauli label such as ``"IZXI"`` reads right-to-left: qubit 0 = I, qubit 1 = X, ...
exactly like ``qiskit.quantum_info.SparsePauliOp``. ``pauli_matrix`` reproduces
``SparsePauliOp(label).to_matrix()`` (tested).

The single source of truth for the model is :func:`pauli_terms`: the classical solver
builds H from it, and the Trotter circuit exponentiates it term by term. A mistake in the
decomposition therefore cannot make the circuit "agree" with the solver by accident;
the analytic limits in :mod:`classical.analytic` pin the decomposition itself.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from rpbench.params import RadicalPairParams

_P: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}

PauliTerm = tuple[str, float]  # (label, real coefficient)


def pauli_matrix(label: str) -> sp.csr_matrix:
    """Sparse matrix of a Pauli string in little-endian (Qiskit) order."""
    m: sp.csr_matrix = sp.identity(1, dtype=complex, format="csr")
    for ch in label:  # leftmost char = highest qubit -> outermost kron factor
        m = sp.kron(m, sp.csr_matrix(_P[ch]), format="csr")
    return m


def single_qubit_label(n: int, q: int, p: str) -> str:
    chars = ["I"] * n
    chars[n - 1 - q] = p
    return "".join(chars)


def two_qubit_label(n: int, q1: int, p1: str, q2: int, p2: str) -> str:
    chars = ["I"] * n
    chars[n - 1 - q1] = p1
    chars[n - 1 - q2] = p2
    return "".join(chars)


def field_direction(theta: float) -> np.ndarray:
    """Unit vector of the external field in the hyperfine principal frame (xz plane)."""
    return np.array([np.sin(theta), 0.0, np.cos(theta)])


def pauli_terms(params: RadicalPairParams, theta: float) -> list[PauliTerm]:
    """2-local Pauli decomposition of H(theta) in rad/us. Terms with |coeff| < 1e-15 are dropped."""
    n = params.n_spins
    nvec = field_direction(theta)
    terms: list[PauliTerm] = []
    # Zeeman: omega (n . S) = omega/2 (n_x X + n_y Y + n_z Z)
    for e, omega in enumerate(params.omega):
        for comp, p in zip(nvec, ("X", "Y", "Z")):
            terms.append((single_qubit_label(n, e, p), 0.5 * omega * comp))
    # Hyperfine: S_e . A . I_i = sum_k A_k/4 sigma_k^e sigma_k^i (diagonal tensor)
    for i, (nuc, A) in enumerate(zip(params.nuclei, params.hyperfine_rad_per_us)):
        q_nuc = 2 + i
        for A_k, p in zip(A, ("X", "Y", "Z")):
            terms.append((two_qubit_label(n, nuc.electron, p, q_nuc, p), 0.25 * float(A_k)))
    # Exchange J S1.S2 = J/4 (XX + YY + ZZ); dipolar D(3 S1z S2z - S1.S2) = D/2 ZZ - D/4 (XX + YY)
    J, D = params.J, params.D
    terms.append((two_qubit_label(n, 0, "X", 1, "X"), 0.25 * J - 0.25 * D))
    terms.append((two_qubit_label(n, 0, "Y", 1, "Y"), 0.25 * J - 0.25 * D))
    terms.append((two_qubit_label(n, 0, "Z", 1, "Z"), 0.25 * J + 0.5 * D))
    return [(lbl, c) for lbl, c in terms if abs(c) > 1e-15]


def hamiltonian(params: RadicalPairParams, theta: float) -> sp.csr_matrix:
    n = params.n_spins
    H: sp.csr_matrix = sp.csr_matrix((2**n, 2**n), dtype=complex)
    for lbl, c in pauli_terms(params, theta):
        H = H + c * pauli_matrix(lbl)
    return H.tocsr()


def singlet_projector(n: int) -> sp.csr_matrix:
    """P_S = |S><S| on qubits (0,1) tensor identity on the rest; |S><S| = (1 - XX - YY - ZZ)/4."""
    P = pauli_matrix("I" * n).astype(complex)
    for p in ("X", "Y", "Z"):
        P = P - pauli_matrix(two_qubit_label(n, 0, p, 1, p))
    return (0.25 * P).tocsr()


def triplet_projector(n: int) -> sp.csr_matrix:
    return (sp.identity(2**n, dtype=complex, format="csr") - singlet_projector(n)).tocsr()


def haberkorn_K(params: RadicalPairParams) -> sp.csr_matrix:
    """K = k_S/2 P_S + k_T/2 P_T; the Haberkorn equation is drho/dt = -i[H,rho] - {K,rho}."""
    n = params.n_spins
    return (0.5 * params.k_S * singlet_projector(n) + 0.5 * params.k_T * triplet_projector(n)).tocsr()


def initial_state(params: RadicalPairParams) -> sp.csr_matrix:
    """Singlet-born pair with unpolarised nuclei: rho0 = P_S / 2^m (trace one)."""
    return (singlet_projector(params.n_spins) / 2**params.n_nuclei).tocsr()


def singlet_vector() -> np.ndarray:
    """|S> on two qubits (little-endian): (|01> - |10>)/sqrt2 with |q1 q0>."""
    v = np.zeros(4, dtype=complex)
    v[1] = 1 / np.sqrt(2)   # q1=0, q0=1
    v[2] = -1 / np.sqrt(2)  # q1=1, q0=0
    return v


def initial_pure_states(params: RadicalPairParams) -> np.ndarray:
    """Columns: |S> (x) |m> for every nuclear basis state m. rho0 = (1/2^m) sum_m |psi_m><psi_m|."""
    m = params.n_nuclei
    s = singlet_vector()
    cols = []
    for idx in range(2**m):
        nuc = np.zeros(2**m, dtype=complex)
        nuc[idx] = 1.0
        cols.append(np.kron(nuc, s))  # nuclei are the high qubits -> outer factor
    return np.array(cols).T
