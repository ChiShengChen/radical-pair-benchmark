"""Qubit encoding of the radical pair.

  qubit 0, 1      electron spins S1, S2
  qubit 2..m+1    nuclear spins (spin-1/2 each), YAML order
  then ancillas   route 3: one ("no-jump" check); route 2: two ("S jump", "T jump")

|up> = |0>. The singlet |S> = (|01> - |10>)/sqrt2 (little-endian |q1 q0>) is prepared by
``prepare_singlet``; its inverse ``to_singlet_basis`` maps |S> -> |00> so a computational
measurement of (q0, q1) reading 00 is the singlet outcome and anything else a triplet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


@dataclass(frozen=True)
class QubitLayout:
    n_nuclei: int
    n_ancilla: int = 0

    @property
    def electrons(self) -> tuple[int, int]:
        return (0, 1)

    @property
    def nuclei(self) -> list[int]:
        return list(range(2, 2 + self.n_nuclei))

    @property
    def ancillas(self) -> list[int]:
        return list(range(2 + self.n_nuclei, 2 + self.n_nuclei + self.n_ancilla))

    @property
    def n_system(self) -> int:
        return 2 + self.n_nuclei

    @property
    def n_qubits(self) -> int:
        return self.n_system + self.n_ancilla


def prepare_singlet(qc: QuantumCircuit, q0: int = 0, q1: int = 1) -> None:
    """|00> -> (|01> - |10>)/sqrt2 up to a global phase (checked in tests)."""
    qc.x(q1)
    qc.h(q0)
    qc.cx(q0, q1)
    qc.z(q0)


def to_singlet_basis(qc: QuantumCircuit, q0: int = 0, q1: int = 1) -> None:
    """Inverse of prepare_singlet: |S> -> |00>, triplets -> {01, 10, 11}."""
    qc.z(q0)
    qc.cx(q0, q1)
    qc.h(q0)
    qc.x(q1)


def from_singlet_basis(qc: QuantumCircuit, q0: int = 0, q1: int = 1) -> None:
    prepare_singlet(qc, q0, q1)


def prepare_initial_state(layout: QubitLayout, nuclear_config: int) -> QuantumCircuit:
    """Singlet electrons, nuclei in computational basis state `nuclear_config` (bit i -> nucleus i).
    Averaging over all 2^m configs reproduces the unpolarised nuclear state rho_nuc = I/2^m."""
    qc = QuantumCircuit(layout.n_qubits)
    prepare_singlet(qc, *layout.electrons)
    for i, q in enumerate(layout.nuclei):
        if (nuclear_config >> i) & 1:
            qc.x(q)
    return qc


def nuclear_configs(n_nuclei: int, sample: int | None = None, seed: int = 0) -> list[int]:
    """All 2^m nuclear basis states, or a seeded random subset for large m (Phase 6)."""
    total = 2**n_nuclei
    if sample is None or sample >= total:
        return list(range(total))
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(total, size=sample, replace=False))


def singlet_statevector(n_qubits: int) -> np.ndarray:
    qc = QuantumCircuit(n_qubits)
    prepare_singlet(qc)
    return np.asarray(Statevector(qc).data)
