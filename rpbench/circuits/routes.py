"""Three implementations of Haberkorn recombination on a gate-based device.

All routes share the Trotter step U(dt) of :mod:`circuits.trotter` and the singlet-born
initial state. They differ in how the population loss -{K, rho} is realised:

Route 1  "haberkorn"      Unitary circuits only. For k_S = k_T = k the decay is a scalar,
                          rho(t) = e^{-kt} U rho0 U^dag, so Phi_S = k \\int e^{-kt} p_S(t) dt is
                          obtained from p_S(t_j) measured on a time grid and weighted
                          classically ("post-processing normalisation"). For k_S != k_T the
                          same estimator with k_mean is a *model approximation*; its bias is
                          reported in Phase 2 (evidence) and not hidden.
Route 2  "quantum_jump"   One circuit per (theta, nuclear config). After each step two
                          ancillas are rotated conditioned on the S / T subspace by angles
                          with sin^2(a/2) = 1 - e^{-k dt}, measured and reset: a "1" is a recombination
                          event through that channel and the trajectory is finished (later
                          bits are ignored). Survivors are assigned by a final S/T measurement.
                          Phi_S = (#S events) / shots. Exact unravelling of Haberkorn: the
                          no-jump Kraus operator is e^{-K dt} = e^{-k_S dt/2} P_S + e^{-k_T dt/2} P_T.
Route 3  "post_selection" One ancilla implements the same no-jump operator; shots where the
                          ancilla ever fired are discarded. The kept fraction times the
                          singlet probability of the kept shots estimates Tr[P_S rho~(t_j)] for
                          the un-normalised state, and Phi_S = k_S \\int Tr[P_S rho~] dt by
                          quadrature on the time grid.

For every route, ``ideal_*`` evaluates the *same discretisation* to infinite-shot precision
with the numpy engine (Trotter error only); ``*_circuits`` builds the Qiskit circuits and
``estimate_*`` turns their counts into Phi_S. The two paths are tied together by tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate

from rpbench.circuits import engine
from rpbench.circuits.encoding import (QubitLayout, from_singlet_basis, nuclear_configs, prepare_initial_state,
                               to_singlet_basis)
from rpbench.circuits.trotter import hamiltonian_terms, trotter_step
from rpbench.params import RadicalPairParams

Route = Literal["haberkorn", "quantum_jump", "post_selection"]
ROUTES: tuple[Route, ...] = ("haberkorn", "quantum_jump", "post_selection")
ROUTE_LABELS = {"haberkorn": "1: Haberkorn (unitary + weights)",
                "quantum_jump": "2: quantum jump (measure + reset)",
                "post_selection": "3: non-Hermitian + post-selection"}


@dataclass(frozen=True)
class RouteConfig:
    n_steps: int
    T_max_lifetimes: float = 8.0   # integrate to T_max = this / k_mean; tail e^{-8} ~ 3e-4
    measure_every: int = 1         # routes 1 & 3: time-grid stride in Trotter steps
    order: int = 1                 # Trotter order (1 or 2)

    def __post_init__(self) -> None:
        if self.n_steps % self.measure_every:
            raise ValueError("n_steps must be a multiple of measure_every")

    @classmethod
    def for_grid(cls, n_steps: int, grid_points: int, T_max_lifetimes: float = 8.0, order: int = 1) -> "RouteConfig":
        """Largest stride that divides n_steps and gives at least `grid_points` intervals."""
        stride = max(1, n_steps // grid_points)
        while n_steps % stride:
            stride -= 1
        return cls(n_steps=n_steps, T_max_lifetimes=T_max_lifetimes, measure_every=stride, order=order)

    def T_max(self, params: RadicalPairParams) -> float:
        return self.T_max_lifetimes / params.k_mean

    def dt(self, params: RadicalPairParams) -> float:
        return self.T_max(params) / self.n_steps

    def grid(self) -> list[int]:
        return list(range(0, self.n_steps + 1, self.measure_every))

    def times(self, params: RadicalPairParams) -> np.ndarray:
        return np.array(self.grid()) * self.dt(params)


def jump_probabilities(params: RadicalPairParams, dt: float) -> tuple[float, float]:
    """Per-step recombination probabilities 1 - e^{-k dt}: the ancilla check then implements
    exactly e^{-K dt} = e^{-k_S dt/2} P_S + e^{-k_T dt/2} P_T on the no-jump branch, so the
    step U(dt) e^{-K dt} is a first-order splitting of e^{-i H_eff dt}."""
    return 1.0 - np.exp(-params.k_S * dt), 1.0 - np.exp(-params.k_T * dt)


def jump_angles(params: RadicalPairParams, dt: float) -> tuple[float, float]:
    """RY angles with sin^2(a/2) = 1 - e^{-k dt}."""
    p_S, p_T = jump_probabilities(params, dt)
    return 2 * np.arcsin(np.sqrt(p_S)), 2 * np.arcsin(np.sqrt(p_T))


# ---------------------------------------------------------------------------------------
# quadrature helpers shared by the ideal evaluators and the count estimators
# ---------------------------------------------------------------------------------------
def exp_kernel_weights(times: np.ndarray, k: float) -> np.ndarray:
    """Weights w_j such that sum_j w_j q_j = int_0^T e^{-k t} q(t) dt exactly for q piecewise linear
    on the grid. Unlike the trapezoid rule this integrates the decay kernel analytically, so the
    grid only has to resolve q(t) (the singlet probability), not e^{-kt}."""
    t = np.asarray(times, dtype=float)
    w = np.zeros_like(t)
    for j in range(len(t) - 1):
        a, b = t[j], t[j + 1]
        h = b - a
        if h <= 0:
            continue
        if k * h < 1e-12:
            w[j] += 0.5 * h
            w[j + 1] += 0.5 * h
            continue
        ea, eb = np.exp(-k * a), np.exp(-k * b)
        I0 = (ea - eb) / k                                   # int e^{-kt} dt
        I1 = (a * ea - b * eb) / k + (ea - eb) / k**2        # int t e^{-kt} dt
        # q(t) = q_j (b - t)/h + q_{j+1} (t - a)/h
        w[j] += (b * I0 - I1) / h
        w[j + 1] += (I1 - a * I0) / h
    return w


def route1_yield_from_grid(params: RadicalPairParams, times: np.ndarray, p_S: np.ndarray) -> float:
    """Phi_S = k_S int_0^T e^{-k_mean t} p_S(t) dt (exponential kernel, p_S piecewise linear)
    + tail with p_S frozen beyond T_max."""
    k = params.k_mean
    w = exp_kernel_weights(times, k)
    integral = float(np.sum(w * p_S))
    tail = float(p_S[-1] * np.exp(-k * times[-1]) / k)
    return params.k_S * (integral + tail)


def route3_yield_from_grid(params: RadicalPairParams, times: np.ndarray, p_S_unnorm: np.ndarray) -> float:
    """Phi_S = k_S int_0^T Tr[P_S rho~(t)] dt. The un-normalised singlet population is written as
    e^{-k_mean t} q(t) with q piecewise linear, so the same exponential-kernel weights apply;
    tail with q frozen beyond T_max."""
    k = params.k_mean
    q = np.asarray(p_S_unnorm) * np.exp(k * np.asarray(times))
    w = exp_kernel_weights(times, k)
    integral = float(np.sum(w * q))
    tail = float(q[-1] * np.exp(-k * times[-1]) / k)
    return params.k_S * (integral + tail)


# ---------------------------------------------------------------------------------------
# ideal (infinite-shot) evaluation with the numpy engine
# ---------------------------------------------------------------------------------------
def _batch(params: RadicalPairParams, configs: list[int] | None) -> tuple[np.ndarray, int]:
    cfgs = configs if configs is not None else nuclear_configs(params.n_nuclei)
    return engine.initial_batch(params.n_nuclei, cfgs), 2 + params.n_nuclei


def ideal_route1(params: RadicalPairParams, theta: float, cfg: RouteConfig, configs: list[int] | None = None) -> float:
    psi, n = _batch(params, configs)
    terms = hamiltonian_terms(params, theta)
    dt = cfg.dt(params)
    grid = set(cfg.grid())
    p_S = [engine.singlet_probability(psi, n).mean()]
    for j in range(1, cfg.n_steps + 1):
        psi = engine.apply_trotter_step(psi, n, terms, dt, cfg.order)
        if j in grid:
            p_S.append(engine.singlet_probability(psi, n).mean())
    return route1_yield_from_grid(params, cfg.times(params), np.array(p_S))


def ideal_route2(params: RadicalPairParams, theta: float, cfg: RouteConfig, configs: list[int] | None = None) -> tuple[float, float]:
    """Returns (Phi_S estimate, survival at T_max). Midpoint schedule: U(dt/2) [check U(dt)]^(N-1) check U(dt/2)."""
    psi, n = _batch(params, configs)
    terms = hamiltonian_terms(params, theta)
    dt = cfg.dt(params)
    phi = 0.0
    p_jump_S, _ = jump_probabilities(params, dt)
    psi = engine.apply_trotter_step(psi, n, terms, 0.5 * dt, cfg.order)
    for j in range(cfg.n_steps):
        phi += p_jump_S * float(engine.singlet_probability(psi, n).mean())
        psi = engine.apply_no_jump(psi, n, params.k_S, params.k_T, dt)
        psi = engine.apply_trotter_step(psi, n, terms, dt if j < cfg.n_steps - 1 else 0.5 * dt, cfg.order)
    survival = float(engine.norm_squared(psi).mean())
    phi += float(engine.singlet_probability(psi, n).mean())  # survivors assigned by final S/T measurement
    return phi, survival


def ideal_route3(params: RadicalPairParams, theta: float, cfg: RouteConfig, configs: list[int] | None = None) -> float:
    """Same midpoint schedule as route 2; Tr[P_S rho~(t_j)] recorded on the grid (state at t_j is the
    current state plus a trailing half step, which is what the grid circuit ends with)."""
    psi, n = _batch(params, configs)
    terms = hamiltonian_terms(params, theta)
    dt = cfg.dt(params)
    grid = set(cfg.grid())
    p = [engine.singlet_probability(psi, n).mean()]
    psi = engine.apply_trotter_step(psi, n, terms, 0.5 * dt, cfg.order)
    for j in range(1, cfg.n_steps + 1):
        psi = engine.apply_no_jump(psi, n, params.k_S, params.k_T, dt)
        if j in grid:
            p.append(engine.singlet_probability(engine.apply_trotter_step(psi, n, terms, 0.5 * dt, cfg.order), n).mean())
        if j < cfg.n_steps:
            psi = engine.apply_trotter_step(psi, n, terms, dt, cfg.order)
    return route3_yield_from_grid(params, cfg.times(params), np.array(p))


def ideal_yield(route: Route, params: RadicalPairParams, theta: float, cfg: RouteConfig, configs: list[int] | None = None) -> float:
    if route == "haberkorn":
        return ideal_route1(params, theta, cfg, configs)
    if route == "quantum_jump":
        return ideal_route2(params, theta, cfg, configs)[0]
    return ideal_route3(params, theta, cfg, configs)


def ideal_curve(route: Route, params: RadicalPairParams, cfg: RouteConfig, configs: list[int] | None = None) -> np.ndarray:
    return np.array([ideal_yield(route, params, float(th), cfg, configs) for th in params.thetas])


# ---------------------------------------------------------------------------------------
# Qiskit circuits. One classical register; bit positions documented per route.
# ---------------------------------------------------------------------------------------
def layout_for(route: Route, params: RadicalPairParams) -> QubitLayout:
    n_anc = {"haberkorn": 0, "quantum_jump": 2, "post_selection": 1}[route]
    return QubitLayout(params.n_nuclei, n_anc)


def _no_jump_check(qc: QuantumCircuit, lay: QubitLayout, anc: int, a_S: float, a_T: float) -> None:
    """Ancilla RY(a_T) on the triplet subspace, RY(a_S) on the singlet subspace."""
    q0, q1 = lay.electrons
    to_singlet_basis(qc, q0, q1)
    qc.ry(a_T, anc)
    if abs(a_S - a_T) > 1e-15:
        qc.append(RYGate(a_S - a_T).control(2, ctrl_state="00"), [q0, q1, anc])
    from_singlet_basis(qc, q0, q1)


def _two_channel_check(qc: QuantumCircuit, lay: QubitLayout, anc_S: int, anc_T: int, a_S: float, a_T: float) -> None:
    q0, q1 = lay.electrons
    to_singlet_basis(qc, q0, q1)
    qc.append(RYGate(a_S).control(2, ctrl_state="00"), [q0, q1, anc_S])
    qc.ry(a_T, anc_T)
    qc.append(RYGate(-a_T).control(2, ctrl_state="00"), [q0, q1, anc_T])
    from_singlet_basis(qc, q0, q1)


def _measure_electrons(qc: QuantumCircuit, lay: QubitLayout, c0: int) -> None:
    q0, q1 = lay.electrons
    to_singlet_basis(qc, q0, q1)
    qc.measure(q0, c0)
    qc.measure(q1, c0 + 1)


def route1_circuits(params: RadicalPairParams, theta: float, cfg: RouteConfig, nuclear_config: int, fold: float = 1) -> list[QuantumCircuit]:
    """Bits: 0,1 = electrons in the S/T basis (00 = singlet). One circuit per grid time.
    `fold` may be fractional (partial folding for ZNE): for a circuit with j steps the first
    m = round((fold - 1)/2 * j) steps are folded U -> U U^dag U and the rest are left unfolded, so the
    effective noise scale is 1 + 2m/j (exactly `fold` whenever (fold-1)/2 * j is an integer)."""
    lay = layout_for("haberkorn", params)
    terms = hamiltonian_terms(params, theta)
    plain = trotter_step(terms, cfg.dt(params), lay, 1, cfg.order)
    folded = trotter_step(terms, cfg.dt(params), lay, 3, cfg.order)
    out = []
    for j in cfg.grid():
        if float(fold).is_integer() and int(fold) % 2 == 1:   # odd integer: fold every step
            m = j if int(fold) >= 3 else 0
            step_full = trotter_step(terms, cfg.dt(params), lay, int(fold), cfg.order) if int(fold) > 3 else folded
        else:                                                   # fractional or even: fold the first m steps once
            m = int(round((fold - 1) / 2 * j))
            step_full = folded
        qc = QuantumCircuit(lay.n_qubits, 2, name=f"r1_th{theta:.3f}_j{j}_c{nuclear_config}_f{fold:g}")
        qc.compose(prepare_initial_state(lay, nuclear_config), inplace=True)
        for i in range(j):
            qc.compose(step_full if i < m else plain, inplace=True)
        _measure_electrons(qc, lay, 0)
        out.append(qc)
    return out


def route2_circuit(params: RadicalPairParams, theta: float, cfg: RouteConfig, nuclear_config: int, fold: int = 1) -> QuantumCircuit:
    """Bits: 2j = S-jump at check j, 2j+1 = T-jump at check j (j = 0..N-1); 2N, 2N+1 = final electrons.
    Checks sit at step midpoints: U(dt/2) [check U(dt)]^(N-1) check U(dt/2)."""
    lay = layout_for("quantum_jump", params)
    N = cfg.n_steps
    dt = cfg.dt(params)
    a_S, a_T = jump_angles(params, dt)
    terms = hamiltonian_terms(params, theta)
    step = trotter_step(terms, dt, lay, fold, cfg.order)
    half = trotter_step(terms, 0.5 * dt, lay, fold, cfg.order)
    anc_S, anc_T = lay.ancillas
    qc = QuantumCircuit(lay.n_qubits, 2 * N + 2, name=f"r2_th{theta:.3f}_c{nuclear_config}")
    qc.compose(prepare_initial_state(lay, nuclear_config), inplace=True)
    qc.compose(half, inplace=True)
    for j in range(N):
        _two_channel_check(qc, lay, anc_S, anc_T, a_S, a_T)
        qc.measure(anc_S, 2 * j)
        qc.measure(anc_T, 2 * j + 1)
        qc.reset(anc_S)
        qc.reset(anc_T)
        qc.compose(step if j < N - 1 else half, inplace=True)
    _measure_electrons(qc, lay, 2 * N)
    return qc


def route3_circuits(params: RadicalPairParams, theta: float, cfg: RouteConfig, nuclear_config: int, fold: int = 1) -> list[QuantumCircuit]:
    """Circuit for grid time t_j: bits 0..j-1 = ancilla at each check (all 0 = kept), bits j, j+1 = electrons.
    Midpoint schedule U(dt/2) [check U(dt)]^(j-1) check U(dt/2); j = 0 is state preparation only."""
    lay = layout_for("post_selection", params)
    dt = cfg.dt(params)
    a_S, a_T = jump_angles(params, dt)
    terms = hamiltonian_terms(params, theta)
    step = trotter_step(terms, dt, lay, fold, cfg.order)
    half = trotter_step(terms, 0.5 * dt, lay, fold, cfg.order)
    anc = lay.ancillas[0]
    out = []
    for j in cfg.grid():
        qc = QuantumCircuit(lay.n_qubits, j + 2, name=f"r3_th{theta:.3f}_j{j}_c{nuclear_config}")
        qc.compose(prepare_initial_state(lay, nuclear_config), inplace=True)
        if j > 0:
            qc.compose(half, inplace=True)
            for i in range(j):
                _no_jump_check(qc, lay, anc, a_S, a_T)
                qc.measure(anc, i)
                qc.reset(anc)
                qc.compose(step if i < j - 1 else half, inplace=True)
        _measure_electrons(qc, lay, j)
        out.append(qc)
    return out


def route_circuits(route: Route, params: RadicalPairParams, theta: float, cfg: RouteConfig, nuclear_config: int, fold: float = 1) -> list[QuantumCircuit]:
    if route == "haberkorn":
        return route1_circuits(params, theta, cfg, nuclear_config, fold)
    if route == "quantum_jump":
        return [route2_circuit(params, theta, cfg, nuclear_config, int(fold))]
    return route3_circuits(params, theta, cfg, nuclear_config, int(fold))


# ---------------------------------------------------------------------------------------
# estimators from counts. Keys are Qiskit bitstrings: character at position len-1-i is bit i.
# ---------------------------------------------------------------------------------------
def _bit(key: str, i: int) -> int:
    return int(key[len(key) - 1 - i])


def _shots(counts: Mapping[str, float]) -> float:
    return sum(counts.values())


def estimate_route1(params: RadicalPairParams, cfg: RouteConfig, counts_per_time: Sequence[Mapping[str, float]]) -> float:
    p_S = []
    for counts in counts_per_time:
        n_s = sum(v for k, v in counts.items() if _bit(k, 0) == 0 and _bit(k, 1) == 0)
        p_S.append(n_s / _shots(counts))
    return route1_yield_from_grid(params, cfg.times(params), np.array(p_S))


def classify_route2_shot(key: str, n_steps: int) -> Literal["S", "T", "S_final", "T_final"]:
    for j in range(n_steps):
        s, t = _bit(key, 2 * j), _bit(key, 2 * j + 1)
        if s:
            return "S"
        if t:
            return "T"
    return "S_final" if (_bit(key, 2 * n_steps) == 0 and _bit(key, 2 * n_steps + 1) == 0) else "T_final"


def estimate_route2(params: RadicalPairParams, cfg: RouteConfig, counts: Mapping[str, float]) -> tuple[float, float]:
    """(Phi_S, unresolved fraction)."""
    n_S: float = 0.0
    n_unres: float = 0.0
    for k, v in counts.items():
        c = classify_route2_shot(k, cfg.n_steps)
        if c in ("S", "S_final"):
            n_S += v
        if c.endswith("final"):
            n_unres += v
    tot = _shots(counts)
    return n_S / tot, n_unres / tot


def estimate_route3(params: RadicalPairParams, cfg: RouteConfig, counts_per_time: Sequence[Mapping[str, float]]) -> tuple[float, float]:
    """(Phi_S, mean kept fraction over the grid)."""
    p_un, kept = [], []
    for j, counts in zip(cfg.grid(), counts_per_time):
        tot = _shots(counts)
        surv = {k: v for k, v in counts.items() if all(_bit(k, i) == 0 for i in range(j))}
        n_kept = sum(surv.values())
        n_s = sum(v for k, v in surv.items() if _bit(k, j) == 0 and _bit(k, j + 1) == 0)
        p_un.append(n_s / tot)
        kept.append(n_kept / tot)
    return route3_yield_from_grid(params, cfg.times(params), np.array(p_un)), float(np.mean(kept))


def estimate_from_counts(route: Route, params: RadicalPairParams, cfg: RouteConfig, counts: Sequence[Mapping[str, float]]) -> float:
    if route == "haberkorn":
        return estimate_route1(params, cfg, counts)
    if route == "quantum_jump":
        return estimate_route2(params, cfg, counts[0])[0]
    return estimate_route3(params, cfg, counts)[0]
