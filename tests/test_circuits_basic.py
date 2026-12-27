"""Encoding, Trotter circuit and numpy engine agree with Qiskit and with the exact solver."""
from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from scipy.linalg import expm

from rpbench.circuits import engine
from rpbench.circuits.encoding import QubitLayout, prepare_initial_state, prepare_singlet, to_singlet_basis
from rpbench.circuits.trotter import hamiltonian_terms, resources, trotter_circuit, trotter_step
from rpbench.classical.exact_solver import unnormalised_singlet_trace
from rpbench.classical.spin_ops import hamiltonian, singlet_vector
from rpbench.params import default_params


def _phase_free_close(a: np.ndarray, b: np.ndarray) -> bool:
    ph = np.vdot(b, a)
    return bool(abs(abs(ph) - 1) < 1e-10) and np.allclose(a, ph / abs(ph) * b)


def test_prepare_singlet_and_inverse() -> None:
    qc = QuantumCircuit(2)
    prepare_singlet(qc)
    assert _phase_free_close(np.asarray(Statevector(qc).data), singlet_vector())
    to_singlet_basis(qc)
    assert _phase_free_close(np.asarray(Statevector(qc).data), np.array([1, 0, 0, 0], dtype=complex))


def test_initial_state_matches_engine_batch() -> None:
    lay = QubitLayout(n_nuclei=2)
    for cfg in range(4):
        sv = np.asarray(Statevector(prepare_initial_state(lay, cfg)).data)
        ref = engine.initial_batch(2, [cfg])[:, 0]
        assert _phase_free_close(sv, ref)


def test_trotter_step_matches_engine_and_small_dt_limit() -> None:
    p = default_params()
    lay = QubitLayout(n_nuclei=p.n_nuclei)
    terms = hamiltonian_terms(p, 0.8)
    dt = 1e-3
    U = Operator(trotter_step(terms, dt, lay)).data
    psi0 = engine.initial_batch(2, [0, 3])
    # engine vs qiskit circuit (exact same discretisation)
    assert np.allclose(U @ psi0, engine.apply_trotter_step(psi0, lay.n_qubits, terms, dt), atol=1e-12)
    # first-order Trotter vs exact propagator: error <= dt^2 (sum|c|)^2 and scales as dt^2
    total = sum(abs(c) for _, c in terms)
    H = hamiltonian(p, 0.8).toarray()
    err1 = np.linalg.norm(U - expm(-1j * H * dt), 2)
    assert err1 < dt**2 * total**2
    U2 = Operator(trotter_step(terms, dt / 2, lay)).data
    err2 = np.linalg.norm(U2 - expm(-1j * H * dt / 2), 2)
    assert 3.0 < err1 / err2 < 5.0


def test_trotter_circuit_converges_to_unitary_singlet_probability() -> None:
    """Without recombination the engine's p_S(t) must converge to the exact unitary p_S(t)."""
    p = default_params()
    p_nodecay = p.model_copy(update={"recombination": p.recombination.model_copy(update={"k_S_per_us": 1e-9, "k_T_per_us": 1e-9})})
    lay = QubitLayout(n_nuclei=p.n_nuclei)
    n = lay.n_qubits
    t = 0.05
    times = np.array([t])
    ref, _ = unnormalised_singlet_trace(p_nodecay, 0.8, times)
    errs = []
    for n_steps in (20, 80, 320):
        terms = hamiltonian_terms(p, 0.8)
        psi = engine.initial_batch(2, [0, 1, 2, 3])
        for _ in range(n_steps):
            psi = engine.apply_trotter_step(psi, n, terms, t / n_steps)
        errs.append(abs(engine.singlet_probability(psi, n).mean() - ref[0]))
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-3


def test_no_jump_operator() -> None:
    n = 4
    psi = engine.initial_batch(2, [0])
    out = engine.apply_no_jump(psi, n, k_S=2.0, k_T=8.0, dt=0.1)
    assert abs(engine.norm_squared(out)[0] - np.exp(-0.2)) < 1e-12  # pure singlet -> e^{-k_S dt}
    # a triplet state decays with k_T
    trip = np.zeros((16, 1), dtype=complex)
    trip[0, 0] = 1.0  # |00> = both up = T+
    out = engine.apply_no_jump(trip, n, 2.0, 8.0, 0.1)
    assert abs(engine.norm_squared(out)[0] - np.exp(-0.8)) < 1e-12


def test_fold_is_identity_in_ideal_case_and_resources_grow() -> None:
    p = default_params()
    lay = QubitLayout(n_nuclei=p.n_nuclei)
    c1 = trotter_circuit(p, 0.3, 0.01, 4, lay, fold=1)
    c3 = trotter_circuit(p, 0.3, 0.01, 4, lay, fold=3)
    assert np.allclose(Operator(c1).data, Operator(c3).data, atol=1e-10)
    r1, r3 = resources(c1), resources(c3)
    assert r3["two_qubit_gates"] > 2 * r1["two_qubit_gates"]
    assert r1["two_qubit_gates"] >= 4 * 9  # 9 two-qubit rotations per step, >= 1 CX each


def test_second_order_step_matches_engine_and_scales_as_dt3() -> None:
    p = default_params()
    lay = QubitLayout(n_nuclei=p.n_nuclei)
    terms = hamiltonian_terms(p, 0.8)
    H = hamiltonian(p, 0.8).toarray()
    psi0 = engine.initial_batch(2, [1, 2])
    errs = []
    for dt in (2e-3, 1e-3):
        U = Operator(trotter_step(terms, dt, lay, order=2)).data
        assert np.allclose(U @ psi0, engine.apply_trotter_step(psi0, lay.n_qubits, terms, dt, order=2), atol=1e-12)
        errs.append(np.linalg.norm(U - expm(-1j * H * dt), 2))
    assert 6.0 < errs[0] / errs[1] < 10.0  # third-order local error: ratio ~ 8
    n1 = trotter_step(terms, 1e-3, lay, order=1).count_ops()
    n2 = trotter_step(terms, 1e-3, lay, order=2).count_ops()
    assert sum(n2.values()) == 2 * sum(n1.values()) - 1
