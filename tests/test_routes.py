"""Routes: circuits reproduce the engine, estimators reproduce ideal values, all converge to exact."""
from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from rpbench.circuits import engine
from rpbench.circuits.encoding import nuclear_configs
from rpbench.circuits.routes import (ROUTES, Route, RouteConfig, estimate_from_counts, ideal_curve, ideal_route1, ideal_route2,
                             ideal_route3, ideal_yield, jump_angles, layout_for, route1_circuits, route2_circuit,
                             route3_circuits, route_circuits)
from rpbench.circuits.simulate import Backend, run_route
from rpbench.classical.exact_solver import phi_curve, singlet_yield
from rpbench.params import default_params

P = default_params()


def _visibility(c: np.ndarray) -> float:
    return float((c.max() - c.min()) / c.mean())


def test_route1_circuit_probabilities_match_engine() -> None:
    cfg = RouteConfig(n_steps=6, measure_every=2)
    circs = route1_circuits(P, 0.5, cfg, nuclear_config=2)
    n = layout_for("haberkorn", P).n_qubits
    psi = engine.initial_batch(P.n_nuclei, [2])
    from rpbench.circuits.trotter import hamiltonian_terms
    terms = hamiltonian_terms(P, 0.5)
    dt = cfg.dt(P)
    probs = []
    for j in range(cfg.n_steps + 1):
        if j in cfg.grid():
            probs.append(engine.singlet_probability(psi, n)[0])
        psi = engine.apply_trotter_step(psi, n, terms, dt)
    for qc, p_ref in zip(circs, probs):
        qc_nomeas = qc.remove_final_measurements(inplace=False)
        sv = Statevector(qc_nomeas)
        p00 = float(sum(abs(sv.data[i]) ** 2 for i in range(len(sv.data)) if (i & 3) == 0))  # q0=q1=0
        assert abs(p00 - p_ref) < 1e-10


def test_no_jump_check_implements_kraus_operator() -> None:
    """Ancilla=0 branch of route-3's check equals E0 applied to the system, for both channels."""
    from qiskit import QuantumCircuit
    from rpbench.circuits.routes import _no_jump_check
    lay = layout_for("post_selection", P)
    dt = 0.01
    a_S, a_T = jump_angles(P.model_copy(update={"recombination": P.recombination.model_copy(update={"k_T_per_us": 40.0})}), dt)
    pp = P.model_copy(update={"recombination": P.recombination.model_copy(update={"k_T_per_us": 40.0})})
    rng = np.random.default_rng(1)
    psi = rng.normal(size=2**lay.n_system) + 1j * rng.normal(size=2**lay.n_system)
    psi /= np.linalg.norm(psi)
    qc = QuantumCircuit(lay.n_qubits)
    qc.initialize(np.kron([1, 0], psi), range(lay.n_qubits))  # ancilla (top qubit) in |0>
    _no_jump_check(qc, lay, lay.ancillas[0], a_S, a_T)
    sv = np.asarray(Statevector(qc).data).reshape(2, -1)   # [ancilla, system]
    ref = engine.apply_no_jump(psi[:, None], lay.n_system, pp.k_S, pp.k_T, dt)[:, 0]
    assert np.allclose(sv[0], ref, atol=1e-10)
    assert abs(np.sum(np.abs(sv[1]) ** 2) - (1 - np.sum(np.abs(ref) ** 2))) < 1e-10


@pytest.mark.parametrize("route", ROUTES)
def test_shot_estimator_matches_ideal_within_statistics(route: Route) -> None:
    cfg = RouteConfig(n_steps=20, measure_every=5)
    theta = 0.9
    ideal = ideal_yield(route, P, theta, cfg)
    ests = []
    for c in nuclear_configs(P.n_nuclei):
        counts = Backend(seed=3).run_counts(route_circuits(route, P, theta, cfg, c), shots=4000)
        ests.append(estimate_from_counts(route, P, cfg, counts))
    est = float(np.mean(ests))
    # binomial-ish error on Phi ~ 0.5 with 16000 shots ~ 0.004 -> 5 sigma
    assert abs(est - ideal) < 0.02, (route, est, ideal)


def test_ideal_routes_converge_to_exact() -> None:
    exact = singlet_yield(P, 0.9).phi_S
    errs: dict[str, list[float]] = {r: [] for r in ROUTES}
    for n in (40, 160, 640):
        cfg = RouteConfig(n_steps=n)
        for r in ROUTES:
            errs[r].append(abs(ideal_yield(r, P, 0.9, cfg) - exact))
    floor = 5e-4  # finite T_max tail (e^{-8}) and survivor assignment
    for r in ROUTES:
        assert errs[r][2] < 2e-3, (r, errs[r])
        assert (errs[r][0] > errs[r][1] > errs[r][2]) or max(errs[r]) < floor, (r, errs[r])


def test_route1_biased_when_rates_differ_but_routes_2_3_are_not() -> None:
    pp = P.model_copy(update={"recombination": P.recombination.model_copy(update={"k_T_per_us": 60.0})})
    exact = singlet_yield(pp, 0.9).phi_S
    cfg = RouteConfig(n_steps=1600)
    e1 = abs(ideal_route1(pp, 0.9, cfg) - exact)
    e2 = abs(ideal_route2(pp, 0.9, cfg)[0] - exact)
    e3 = abs(ideal_route3(pp, 0.9, cfg) - exact)
    assert e2 < 2e-3 and e3 < 2e-3
    assert e1 > 10 * max(e2, e3)


def test_run_route_returns_curve_and_resources() -> None:
    cfg = RouteConfig(n_steps=8, measure_every=4)
    run = run_route("post_selection", P, cfg, shots=200, thetas=np.array([0.0, 1.0]))
    assert run.phi.shape == (2,) and run.n_circuits == 3 * 4 * 2
    assert run.total_two_qubit_gates > 0 and run.n_qubits == 5


def test_exp_kernel_weights_are_exact_for_linear_q() -> None:
    from rpbench.circuits.routes import exp_kernel_weights
    k = 3.0
    t = np.array([0.0, 0.4, 0.5, 1.3, 2.0])
    w = exp_kernel_weights(t, k)
    for a, b in ((1.0, 0.0), (0.0, 1.0), (0.7, -0.2)):
        q = a + b * t
        exact = a * (1 - np.exp(-k * 2.0)) / k + b * ((1 - np.exp(-k * 2.0)) / k**2 - 2.0 * np.exp(-k * 2.0) / k)
        assert abs(np.sum(w * q) - exact) < 1e-12
    # k -> 0 limit reduces to the trapezoid rule
    w0 = exp_kernel_weights(t, 0.0)
    assert np.allclose(w0, np.array([0.2, 0.25, 0.45, 0.75, 0.35]))


def test_partial_folding_is_ideal_identity_and_scales_cx() -> None:
    from qiskit.quantum_info import Statevector
    from rpbench.circuits.trotter import resources
    cfg = RouteConfig.for_grid(16, 4)
    base = route1_circuits(P, 0.5, cfg, 0, 1)
    for fold in (1.5, 2.0, 3):
        fc = route1_circuits(P, 0.5, cfg, 0, fold)
        for j, (a, b) in zip(cfg.grid(), zip(base, fc)):
            sa = Statevector(a.remove_final_measurements(inplace=False)).data
            sb = Statevector(b.remove_final_measurements(inplace=False)).data
            assert abs(abs(np.vdot(sa, sb)) - 1) < 1e-9
            if j > 0:
                ra, rb = resources(a)["two_qubit_gates"], resources(b)["two_qubit_gates"]
                assert abs(rb / ra - fold) < 0.15, (fold, j, ra, rb)
