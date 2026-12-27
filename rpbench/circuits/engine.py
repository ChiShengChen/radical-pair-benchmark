"""Exact (infinite-shot) evaluation of the circuit discretisation with numpy.

The Qiskit circuits are what runs on Aer and hardware. To test Trotter convergence
without shot noise, and to evaluate the 8- and 12-qubit models where building unitaries
is wasteful, this module applies the *same* sequence of Pauli rotations and the same
no-jump Kraus operator to a batch of statevectors (columns). Agreement with
``qiskit.quantum_info.Statevector`` on the real circuits is a unit test.

State layout: array (2**n, B); amplitude index = sum_q b_q 2**q (Qiskit little-endian).
"""
from __future__ import annotations

import numpy as np

from rpbench.classical.spin_ops import PauliTerm, singlet_vector

_SINGLET4 = np.outer(singlet_vector(), singlet_vector().conj())  # |S><S| on qubits (1,0)


def _axis(n: int, q: int) -> int:
    return n - 1 - q  # reshape (2,)*n puts qubit n-1 first


def apply_pauli(psi: np.ndarray, n: int, q: int, p: str) -> np.ndarray:
    """P_q psi for a batch psi of shape (2**n, B)."""
    B = psi.shape[1]
    t = psi.reshape((2,) * n + (B,))
    ax = _axis(n, q)
    if p == "X":
        out = np.flip(t, axis=ax)
    elif p == "Z":
        sign = np.array([1.0, -1.0]).reshape([2 if i == ax else 1 for i in range(n + 1)])
        out = t * sign
    elif p == "Y":  # Y = i X Z
        sign = np.array([1.0, -1.0]).reshape([2 if i == ax else 1 for i in range(n + 1)])
        out = 1j * np.flip(t * sign, axis=ax)
    else:
        raise ValueError(p)
    return out.reshape(psi.shape)


def apply_rotation(psi: np.ndarray, n: int, label: str, angle: float) -> np.ndarray:
    """exp(-i angle/2 P) psi = cos(angle/2) psi - i sin(angle/2) P psi."""
    ppsi = psi
    for i, ch in enumerate(label):
        if ch != "I":
            ppsi = apply_pauli(ppsi, n, n - 1 - i, ch)
    return np.cos(angle / 2) * psi - 1j * np.sin(angle / 2) * ppsi


def apply_trotter_step(psi: np.ndarray, n: int, terms: list[PauliTerm], dt: float, order: int = 1) -> np.ndarray:
    """Mirror of circuits.trotter.trotter_step (same term order, same merging for order 2)."""
    if order == 1:
        for lbl, c in terms:
            psi = apply_rotation(psi, n, lbl, 2.0 * c * dt)
        return psi
    for lbl, c in terms[:-1]:
        psi = apply_rotation(psi, n, lbl, c * dt)
    lbl, c = terms[-1]
    psi = apply_rotation(psi, n, lbl, 2.0 * c * dt)
    for lbl, c in reversed(terms[:-1]):
        psi = apply_rotation(psi, n, lbl, c * dt)
    return psi


def _electron_blocks(psi: np.ndarray, n: int) -> np.ndarray:
    """View (2**(n-2), 4, B): qubits 0,1 are the two lowest bits."""
    return psi.reshape(2 ** (n - 2), 4, psi.shape[1])


def singlet_component(psi: np.ndarray, n: int) -> np.ndarray:
    blocks = _electron_blocks(psi, n)
    return np.einsum("ij,hjb->hib", _SINGLET4, blocks).reshape(psi.shape)


def singlet_probability(psi: np.ndarray, n: int) -> np.ndarray:
    """||P_S psi||^2 per column (un-normalised states allowed)."""
    return np.sum(np.abs(singlet_component(psi, n)) ** 2, axis=0).real


def norm_squared(psi: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(psi) ** 2, axis=0).real


def apply_no_jump(psi: np.ndarray, n: int, k_S: float, k_T: float, dt: float) -> np.ndarray:
    """E0 = e^{-K dt} = e^{-k_S dt/2} P_S + e^{-k_T dt/2} P_T -- the no-jump Kraus operator that
    the ancilla check implements (ancilla measured 0); exact Haberkorn decay over one step."""
    ps = singlet_component(psi, n)
    return np.exp(-0.5 * k_S * dt) * ps + np.exp(-0.5 * k_T * dt) * (psi - ps)


def initial_batch(n_nuclei: int, configs: list[int]) -> np.ndarray:
    """|S> (x) |config> for each nuclear config, as columns of a (2**(n), len(configs)) array."""
    n = 2 + n_nuclei
    s = singlet_vector()
    out = np.zeros((2**n, len(configs)), dtype=complex)
    for b, cfg in enumerate(configs):
        nuc = np.zeros(2**n_nuclei, dtype=complex)
        nuc[cfg] = 1.0
        out[:, b] = np.kron(nuc, s)
    return out
