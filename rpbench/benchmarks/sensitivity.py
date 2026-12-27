"""Sensitivity of V versus fidelity to injected gate noise (Phase 3).

For each noise level p we run the route-1 (unitary) circuit set on the Aer density-matrix
simulator with a depolarizing or dephasing error attached to every gate, and record

  V(p)      the benchmark score computed from the noisy Phi_S(theta),
  F(p)      the mean state fidelity between noisy and ideal circuit outputs over the
            benchmark's whole circuit set (all theta, nuclear configs and grid times),
  F_T(p)    the same restricted to the final grid time (deepest circuits),
  |dPhi|(p) the mean absolute error of the yield itself.

Claim under test: V decays with p much faster than F. Quantified as the ratio of the
initial log-slopes  s_X = -d ln(X/X0)/dp  fitted on the low-noise points, and as the
noise level at which each metric has lost half its value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, phase_damping_error

from rpbench.benchmarks.anisotropy_visibility import visibility, visibility_fit
from rpbench.circuits.encoding import nuclear_configs
from rpbench.circuits.routes import RouteConfig, route1_circuits, route1_yield_from_grid
from rpbench.circuits.trotter import BASIS_GATES
from rpbench.params import RadicalPairParams

NoiseKind = Literal["depolarizing", "dephasing"]
NOISE_KINDS: tuple[NoiseKind, ...] = ("depolarizing", "dephasing")
DEFAULT_LEVELS = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
ONE_QUBIT_FRACTION = 0.1  # 1q gate error = p * this; 2q gate error = p
CHUNK = 96  # circuits per simulator job (memory bound)


def noise_model(kind: NoiseKind, p: float) -> NoiseModel | None:
    if p <= 0:
        return None
    nm = NoiseModel()
    if kind == "depolarizing":
        e1 = depolarizing_error(ONE_QUBIT_FRACTION * p, 1)
        e2 = depolarizing_error(p, 2)
    else:
        e1 = phase_damping_error(ONE_QUBIT_FRACTION * p)
        d = phase_damping_error(p)
        e2 = d.tensor(d)
    nm.add_all_qubit_quantum_error(e1, ["rz", "sx", "x"])
    nm.add_all_qubit_quantum_error(e2, ["cx"])
    return nm


@dataclass
class SensitivityPoint:
    kind: NoiseKind
    p: float
    V: float
    F_mean: float
    F_final: float
    yield_abs_err: float
    phi: np.ndarray
    V_fit: float = float("nan")


@dataclass
class SensitivityResult:
    kind: NoiseKind
    levels: np.ndarray
    V: np.ndarray
    F_mean: np.ndarray
    F_final: np.ndarray
    yield_abs_err: np.ndarray
    phi_curves: np.ndarray
    V_exact: float
    extra: dict[str, float] = field(default_factory=dict)
    V_fit: np.ndarray = field(default_factory=lambda: np.array([]))

    def slopes(self, n_fit: int = 4) -> dict[str, float]:
        """Initial log-slopes of V/V0 and F (and F_final) versus p over the first n_fit nonzero levels."""
        return {"V": initial_log_slope(self.levels, self.V / self.V[0], n_fit),
                "V_fit": initial_log_slope(self.levels, self.V_fit / self.V_fit[0], n_fit) if len(self.V_fit) else float("nan"),
                "F_mean": initial_log_slope(self.levels, self.F_mean, n_fit),
                "F_final": initial_log_slope(self.levels, self.F_final, n_fit)}

    def half_levels(self) -> dict[str, float]:
        return {"V": half_level(self.levels, self.V / self.V[0]),
                "V_fit": half_level(self.levels, self.V_fit / self.V_fit[0]) if len(self.V_fit) else float("nan"),
                "F_mean": half_level(self.levels, self.F_mean),
                "F_final": half_level(self.levels, self.F_final)}


def initial_log_slope(levels: np.ndarray, metric: np.ndarray, n_fit: int = 4) -> float:
    """Least-squares slope of -ln(metric) vs p through the origin on the first n_fit levels > 0
    for which metric > 0.05 (the near-linear regime)."""
    m = np.asarray(metric, dtype=float)
    x = np.asarray(levels, dtype=float)
    ok = (x > 0) & (m > 0.05)
    x, y = x[ok][:n_fit], -np.log(np.clip(m[ok][:n_fit], 1e-300, None))
    if len(x) < 2:
        return float("nan")
    return float(np.sum(x * y) / np.sum(x * x))


def half_level(levels: np.ndarray, metric: np.ndarray) -> float:
    """Noise level where the (normalised) metric first crosses 0.5, log-linear interpolation; inf if never."""
    x = np.asarray(levels, dtype=float)
    m = np.asarray(metric, dtype=float)
    for i in range(1, len(x)):
        if m[i] < 0.5 <= m[i - 1]:
            f = (m[i - 1] - 0.5) / (m[i - 1] - m[i])
            if x[i - 1] <= 0:
                return float(x[i] * f)
            return float(np.exp(np.log(x[i - 1]) + f * (np.log(x[i]) - np.log(x[i - 1]))))
    return float("inf")


def _singlet_prob_from_rho(rho: np.ndarray) -> float:
    d = np.real(np.diag(rho))
    return float(np.sum(d[0::4]))  # q0 = q1 = 0 after the singlet-basis change


def run_noise_level(params: RadicalPairParams, cfg: RouteConfig, kind: NoiseKind, p: float, seed: int = 0,
                    thetas: np.ndarray | None = None, ideal_cache: dict[tuple[int, int, int], np.ndarray] | None = None) -> SensitivityPoint:
    th = params.thetas if thetas is None else thetas
    cfgs = nuclear_configs(params.n_nuclei)
    sim = AerSimulator(method="density_matrix", noise_model=noise_model(kind, p), seed_simulator=seed, max_parallel_experiments=1)
    circuits: list[QuantumCircuit] = []
    index: list[tuple[int, int, int]] = []
    for a, theta in enumerate(th):
        for c in cfgs:
            for j, qc in enumerate(route1_circuits(params, float(theta), cfg, c)):
                q = qc.remove_final_measurements(inplace=False)
                q.save_density_matrix()
                circuits.append(q)
                index.append((a, c, j))
    # Transpile and simulate in chunks: one job over ~1000 circuits let Aer/transpile peak at
    # 52 GB on the shared box (observed in the first Phase 3 run); chunks bound it.
    rhos: list[np.ndarray] = []
    for start in range(0, len(circuits), CHUNK):
        part = circuits[start:start + CHUNK]
        tqc = transpile(part, sim, optimization_level=1, seed_transpiler=seed, num_processes=2)
        result = sim.run(tqc).result()
        rhos.extend(np.asarray(result.data(i)["density_matrix"]) for i in range(len(part)))
        del result, tqc
    grid = cfg.grid()
    pS = np.zeros((len(th), len(cfgs), len(grid)))
    fids: list[float] = []
    fids_final: list[float] = []
    for i, (a, c, j) in enumerate(index):
        rho = rhos[i]
        pS[a, cfgs.index(c), j] = _singlet_prob_from_rho(rho)
        key = (a, c, j)
        if ideal_cache is not None and key in ideal_cache:
            ideal = ideal_cache[key]
        else:
            ideal = np.asarray(Statevector(circuits[i].remove_final_measurements(inplace=False) if False else _strip_save(circuits[i])).data)
            if ideal_cache is not None:
                ideal_cache[key] = ideal
        f = float(state_fidelity(DensityMatrix(rho), Statevector(ideal), validate=False))
        fids.append(f)
        if j == len(grid) - 1:
            fids_final.append(f)
    times = cfg.times(params)
    phi = np.array([route1_yield_from_grid(params, times, pS[a].mean(axis=0)) for a in range(len(th))])
    return SensitivityPoint(kind, p, visibility(phi), float(np.mean(fids)), float(np.mean(fids_final)), float("nan"), phi,
                            visibility_fit(th, phi))


def _strip_save(qc: QuantumCircuit) -> QuantumCircuit:
    out = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:
        if inst.operation.name != "save_density_matrix":
            out.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    return out


def sensitivity_sweep(params: RadicalPairParams, cfg: RouteConfig, kind: NoiseKind, levels: tuple[float, ...] = DEFAULT_LEVELS,
                      exact_curve: np.ndarray | None = None, seed: int = 0, log=None) -> SensitivityResult:
    cache: dict[tuple[int, int, int], np.ndarray] = {}
    pts = []
    for p in levels:
        pt = run_noise_level(params, cfg, kind, p, seed, ideal_cache=cache)
        if exact_curve is not None:
            pt.yield_abs_err = float(np.mean(np.abs(pt.phi - exact_curve)))
        pts.append(pt)
        if log is not None:
            log("noise_level", kind=kind, p=p, V=pt.V, F_mean=pt.F_mean, F_final=pt.F_final)
    V_exact = visibility(exact_curve) if exact_curve is not None else pts[0].V
    return SensitivityResult(kind, np.array(levels), np.array([q.V for q in pts]), np.array([q.F_mean for q in pts]),
                             np.array([q.F_final for q in pts]), np.array([q.yield_abs_err for q in pts]),
                             np.array([q.phi for q in pts]), V_exact, V_fit=np.array([q.V_fit for q in pts]))
