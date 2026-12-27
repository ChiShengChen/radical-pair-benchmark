"""Unit tests for the benchmark score, sensitivity statistics, ZNE and PEC arithmetic."""
from __future__ import annotations

import numpy as np
import pytest

from rpbench.benchmarks.anisotropy_visibility import visibility, visibility_bootstrap
from rpbench.benchmarks.sensitivity import half_level, initial_log_slope
from rpbench.mitigation.pec import quasi_probability, depolarizing_rate_from_infidelity, sample_pec_circuit, count_two_qubit_gates
from rpbench.mitigation.zne import extrapolate


def test_visibility_definition() -> None:
    c = np.array([0.4, 0.5, 0.6])
    assert abs(visibility(c) - 0.2 / 0.5) < 1e-12
    assert visibility(np.full(5, 0.3)) == 0.0
    with pytest.raises(ValueError):
        visibility(np.array([0.1]))


def test_visibility_bootstrap_brackets_truth() -> None:
    p = np.tile(np.linspace(0.4, 0.5, 7)[:, None], (1, 4))
    V, lo, hi = visibility_bootstrap(p, shots_per_point=4000, n_boot=300, seed=1)
    assert lo <= V <= hi and hi - lo < 0.2


def test_log_slope_and_half_level() -> None:
    p = np.array([0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    m = np.exp(-500.0 * p)
    assert abs(initial_log_slope(p, m) - 500.0) < 1e-6
    h = half_level(p, m)
    assert abs(h - np.log(2) / 500.0) / (np.log(2) / 500.0) < 0.15
    assert half_level(p, np.ones_like(p)) == float("inf")


def test_zne_extrapolation_recovers_intercept() -> None:
    s = np.array([1, 3, 5])
    y = 0.7 - 0.02 * s
    assert abs(extrapolate(s, y, "linear") - 0.7) < 1e-12
    assert abs(extrapolate(s, y, "richardson") - 0.7) < 1e-12
    y2 = 0.7 - 0.02 * s + 0.001 * s**2
    assert abs(extrapolate(s, y2, "richardson") - 0.7) < 1e-12
    assert abs(extrapolate(s, y2, "quadratic") - 0.7) < 1e-12


def test_pec_quasi_probability_inverts_depolarizing_channel() -> None:
    """Apply D_p then the sampled inverse (as an exact superoperator) and recover the identity."""
    p = 0.05
    c_I, c_P, gamma = quasi_probability(p)
    assert gamma > 1 and c_P < 0 and abs(c_I + 15 * c_P - 1) < 1e-12  # coefficients sum to 1
    assert abs(depolarizing_rate_from_infidelity(3 * p / 4) - p) < 1e-12
    paulis = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    P2 = [np.kron(paulis[a], paulis[b]) for a in "IXYZ" for b in "IXYZ"]
    rng = np.random.default_rng(0)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = M @ M.conj().T
    rho /= np.trace(rho)
    noisy = (1 - p) * rho + p * np.eye(4) / 4
    inv = c_I * noisy + c_P * sum(Pm @ noisy @ Pm.conj().T for Pm in P2[1:])
    assert np.allclose(inv, rho, atol=1e-12)


def test_pec_sampler_inserts_paulis_with_right_frequency() -> None:
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    for _ in range(200):
        qc.cx(0, 1)
    p = 0.05
    _, c_P, gamma = quasi_probability(p)
    rng = np.random.default_rng(3)
    n_ins, signs = [], []
    for _ in range(50):
        c, s = sample_pec_circuit(qc, p, rng)
        n_ins.append(sum(1 for inst in c.data if len(inst.qubits) == 1))
        signs.append(s)
    assert count_two_qubit_gates(qc) == 200
    expected_rate = 15 * abs(c_P) / gamma
    per_insertion = 32.0 / 15.0  # X, Z -> 1 gate, Y -> 2 gates, averaged over the 15 non-identity pairs
    assert abs(np.mean(n_ins) / 200 - expected_rate * per_insertion) < 0.3 * expected_rate * per_insertion
    assert set(signs) <= {1.0, -1.0}


def test_visibility_fit_is_less_noise_biased_than_range() -> None:
    from rpbench.benchmarks.anisotropy_visibility import visibility_fit
    from rpbench.classical.exact_solver import phi_curve
    from rpbench.params import default_params
    p = default_params()
    th = p.thetas
    exact = phi_curve(p)
    V_true, Vfit_true = visibility(exact), visibility_fit(th, exact)
    assert abs(Vfit_true - V_true) < 0.03  # the fit reproduces the clean curve's visibility closely
    rng = np.random.default_rng(0)
    sigma = 0.008
    bias_range = np.mean([visibility(exact + rng.normal(0, sigma, exact.shape)) for _ in range(300)]) - V_true
    bias_fit = np.mean([visibility_fit(th, exact + rng.normal(0, sigma, exact.shape)) for _ in range(300)]) - Vfit_true
    assert bias_range > 0.01
    assert abs(bias_fit) < 0.3 * bias_range
