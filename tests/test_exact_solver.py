"""Phase 1 tests: Pauli decomposition, exact solver, analytic limits, integrity verifier."""
from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from rpbench.classical import analytic
from rpbench.classical.exact_solver import integrated_state, phi_curve, singlet_yield, unnormalised_singlet_trace
from rpbench.classical.integrity import _delta_g_params, _one_nucleus_zero_field_params, check_rp_exact_solution
from rpbench.classical.spin_ops import (hamiltonian, initial_pure_states, initial_state, pauli_matrix,
                                pauli_terms, singlet_projector, singlet_vector)
from rpbench.params import default_params


@pytest.mark.parametrize("label", ["IIXZ", "YIIX", "ZZII", "IYZI"])
def test_pauli_matrix_matches_qiskit(label: str) -> None:
    ours = pauli_matrix(label).toarray()
    ref = SparsePauliOp(label).to_matrix()
    assert np.allclose(ours, ref)


def test_hamiltonian_equals_sparsepauliop_sum() -> None:
    p = default_params()
    terms = pauli_terms(p, 0.4)
    ref = SparsePauliOp.from_list([(lbl, c) for lbl, c in terms]).to_matrix()
    assert np.allclose(hamiltonian(p, 0.4).toarray(), ref)
    assert all(lbl.replace("I", "").__len__() <= 2 for lbl, _ in terms), "all terms must be 2-local"


def test_hamiltonian_is_hermitian_and_matches_spin_form() -> None:
    p = default_params()
    H = hamiltonian(p, 1.1).toarray()
    assert np.allclose(H, H.conj().T)
    # rebuild from spin operators independently of the Pauli decomposition
    sx, sy, sz = [pauli_matrix(l).toarray() / 2 for l in ("X", "Y", "Z")]
    I2 = np.eye(2)

    def op(q: int, s: np.ndarray) -> np.ndarray:
        mats = [I2] * p.n_spins
        mats[p.n_spins - 1 - q] = s
        out: np.ndarray = np.eye(1)
        for m in mats:
            out = np.kron(out, m)
        return out

    n = np.array([np.sin(1.1), 0, np.cos(1.1)])
    Href = np.zeros_like(H)
    for e in range(2):
        Href = Href + p.omega[e] * (n[0] * op(e, sx) + n[2] * op(e, sz))
    for i, A in enumerate(p.hyperfine_rad_per_us):
        e = p.nuclei[i].electron
        for k, s in enumerate((sx, sy, sz)):
            Href = Href + A[k] * op(e, s) @ op(2 + i, s)
    S1S2 = sum(op(0, s) @ op(1, s) for s in (sx, sy, sz))
    Href = Href + p.J * S1S2 + p.D * (3 * op(0, sz) @ op(1, sz) - S1S2)
    assert np.allclose(H, Href)


def test_singlet_projector_and_initial_state() -> None:
    p = default_params()
    n = p.n_spins
    PS = singlet_projector(n).toarray()
    assert np.allclose(PS @ PS, PS)
    assert abs(np.trace(PS).real - 2**p.n_nuclei) < 1e-12
    s = singlet_vector()
    assert np.allclose((singlet_projector(2).toarray() @ s), s)
    rho0 = initial_state(p).toarray()
    assert abs(np.trace(rho0).real - 1) < 1e-12
    psi = initial_pure_states(p)
    assert np.allclose(psi @ psi.conj().T / psi.shape[1], rho0)


def test_delta_g_closed_form_both_methods() -> None:
    for delta_mT, kS, kT in [(0.0, 5.0, 5.0), (0.2, 3.0, 30.0), (1.0, 50.0, 7.0)]:
        p = _delta_g_params(delta_mT, kS, kT)
        ref = analytic.phi_s_delta_g(p.omega[0] - p.omega[1], kS, kT)
        for m in ("liouville", "sylvester"):
            assert abs(singlet_yield(p, 0.0, method=m).phi_S - ref) < 1e-6, (delta_mT, kS, kT, m)


def test_one_nucleus_zero_field_closed_form_and_trace() -> None:
    p = _one_nucleus_zero_field_params(0.5, 20.0)
    a = p.hyperfine_rad_per_us[0][0]
    assert abs(singlet_yield(p, 0.0).phi_S - analytic.phi_s_one_nucleus_zero_field(a, 20.0)) < 1e-6
    t = np.linspace(0, 0.2, 50)
    pS, norm = unnormalised_singlet_trace(p, 0.0, t)
    assert np.allclose(pS / norm, analytic.p_s_one_nucleus_zero_field(a, t), atol=1e-9)
    assert np.allclose(norm, np.exp(-20.0 * t), atol=1e-9)


def test_mesolve_agrees() -> None:
    p = default_params()
    th = float(p.thetas[2])
    assert abs(singlet_yield(p, th, "mesolve").phi_S - singlet_yield(p, th).phi_S) < 1e-5


def test_integrated_state_solves_the_equation() -> None:
    p = default_params()
    X, _ = integrated_state(p, 0.9, "sylvester")
    from rpbench.classical.spin_ops import haberkorn_K
    A = 1j * hamiltonian(p, 0.9).toarray() + haberkorn_K(p).toarray()
    assert np.allclose(A @ X + X @ A.conj().T, initial_state(p).toarray(), atol=1e-10)


def test_phase1_verifier_passes() -> None:
    checks = check_rp_exact_solution()
    failed = [str(c) for c in checks if not c.passed and c.severity == "blocker"]
    assert not failed, "\n".join(failed)


def test_eig_method_matches_sylvester_on_8_qubits() -> None:
    from rpbench.benchmarks.run_phase6 import scaled_params
    p8 = scaled_params(default_params(), 6)
    a = singlet_yield(p8, 0.7, "sylvester").phi_S
    b = singlet_yield(p8, 0.7, "eig").phi_S
    assert abs(a - b) < 1e-9
