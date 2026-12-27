"""Run route circuits on Qiskit Aer (noiseless, custom noise model, or a fake IBM backend)
and turn counts into Phi_S(theta) curves and resource tallies."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from rpbench.circuits.encoding import nuclear_configs
from rpbench.circuits.routes import Route, RouteConfig, estimate_from_counts, route_circuits
from rpbench.circuits.trotter import BASIS_GATES, resources
from rpbench.params import RadicalPairParams


@dataclass
class Backend:
    """Where circuits run. `fake` is a qiskit_ibm_runtime fake backend (device noise model)."""
    noise_model: NoiseModel | None = None
    fake: Any | None = None
    seed: int = 0
    method: str = "automatic"
    optimization_level: int = 1

    def simulator(self) -> AerSimulator:
        if self.fake is not None:
            return AerSimulator.from_backend(self.fake, seed_simulator=self.seed)
        return AerSimulator(noise_model=self.noise_model, method=self.method, seed_simulator=self.seed)

    def transpile(self, circuits: list[QuantumCircuit]) -> list[QuantumCircuit]:
        if self.fake is not None:
            return list(transpile(circuits, backend=self.fake, optimization_level=self.optimization_level, seed_transpiler=self.seed))
        return list(transpile(circuits, basis_gates=BASIS_GATES, optimization_level=self.optimization_level, seed_transpiler=self.seed))

    def run_counts(self, circuits: list[QuantumCircuit], shots: int) -> list[dict[str, int]]:
        sim = self.simulator()
        tqc = self.transpile(circuits)
        result = sim.run(tqc, shots=shots, seed_simulator=self.seed).result()
        return [result.get_counts(i) for i in range(len(circuits))]


@dataclass
class RouteRun:
    route: Route
    cfg: RouteConfig
    shots_per_circuit: int
    phi: np.ndarray                      # Phi_S(theta), averaged over nuclear configs
    phi_per_config: np.ndarray           # (n_theta, n_configs)
    n_circuits: int
    total_two_qubit_gates: int           # summed over all circuits actually executed
    max_depth: int
    max_two_qubit_gates: int
    n_qubits: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_shots(self) -> int:
        return self.n_circuits * self.shots_per_circuit

    @property
    def shot_weighted_two_qubit_gates(self) -> float:
        return float(self.total_two_qubit_gates * self.shots_per_circuit)


def run_route(route: Route, params: RadicalPairParams, cfg: RouteConfig, shots: int, backend: Backend | None = None,
              configs: list[int] | None = None, fold: int = 1, thetas: np.ndarray | None = None) -> RouteRun:
    backend = backend or Backend()
    cfgs = configs if configs is not None else nuclear_configs(params.n_nuclei)
    th = params.thetas if thetas is None else thetas
    phi = np.zeros((len(th), len(cfgs)))
    n_circ = tot2q = 0
    max_depth = max2q = nq = 0
    for a, theta in enumerate(th):
        for b, c in enumerate(cfgs):
            circs = route_circuits(route, params, float(theta), cfg, c, fold)
            counts = backend.run_counts(circs, shots)
            phi[a, b] = estimate_from_counts(route, params, cfg, counts)
            if a == 0 and b == 0:  # resources are theta/config independent up to 1q angles
                res = [resources(q) for q in circs]
                per_set_2q = sum(r["two_qubit_gates"] for r in res)
                max_depth = max(r["depth"] for r in res)
                max2q = max(r["two_qubit_gates"] for r in res)
                nq = res[0]["n_qubits"]
            n_circ += len(circs)
            tot2q += per_set_2q
    return RouteRun(route, cfg, shots, phi.mean(axis=1), phi, n_circ, tot2q, max_depth, max2q, nq)


def route_resources(route: Route, params: RadicalPairParams, cfg: RouteConfig, fold: int = 1) -> dict[str, int]:
    circs = route_circuits(route, params, float(params.thetas[0]), cfg, 0, fold)
    res = [resources(q) for q in circs]
    n_cfg = 2**params.n_nuclei
    return {"n_circuits_per_theta": len(circs) * n_cfg,
            "two_qubit_gates_per_theta": sum(r["two_qubit_gates"] for r in res) * n_cfg,
            "max_depth": max(r["depth"] for r in res), "max_two_qubit_gates": max(r["two_qubit_gates"] for r in res),
            "n_qubits": res[0]["n_qubits"], "mid_circuit_measurements": max(r["measurements"] for r in res) - 2}
