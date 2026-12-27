"""Probabilistic error cancellation under a local two-qubit depolarizing noise model.

Model: every two-qubit gate of the *device-transpiled* circuit is followed by a 2-qubit
depolarizing channel D_p(rho) = (1 - p) rho + p I/4. Its inverse is the quasi-probability
combination

    D_p = (1 - p) Id + p T,  T = (1/16) sum_P P(.)P  (T rho = I/4),  T^2 = T
    D_p^{-1} = (Id - p T) / (1 - p) = c_I Id + c_P sum_{P != II} P(.)P,
    c_I = (16 - p) / (16 (1 - p)),   c_P = -p / (16 (1 - p)),
    gamma = |c_I| + 15 |c_P| = (16 + 14 p) / (16 (1 - p)).
    (Checked numerically in tests/test_benchmarks_mitigation.py.)

Sampling: after each 2q gate insert Pauli P with probability |c_P|/gamma and record its
sign; the mitigated probability of each bitstring is gamma^N <sign * indicator>. The cost
is gamma^(2N) in variance -- for N two-qubit gates this is what makes PEC impractical at
benchmark depth, and that scaling is itself a result reported in Phase 4.

Noise learning: p is set from the backend's *reported* mean two-qubit gate infidelity e
via p = 4e/3 (average gate fidelity of D_p is 1 - 3p/4). Real devices also have 1q,
readout and non-Markovian errors that this model does not cancel; the residual is what
the verifier measures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from rpbench.circuits.encoding import nuclear_configs
from rpbench.circuits.routes import Route, RouteConfig, estimate_from_counts, route_circuits
from rpbench.circuits.simulate import Backend
from rpbench.params import RadicalPairParams

PAULIS_1Q = ("I", "X", "Y", "Z")


def depolarizing_rate_from_infidelity(e: float) -> float:
    return 4.0 * e / 3.0


def quasi_probability(p: float) -> tuple[float, float, float]:
    """(c_I, c_P, gamma) for the inverse of a 2q depolarizing channel with parameter p."""
    c_I = (16.0 - p) / (16.0 * (1.0 - p))
    c_P = -p / (16.0 * (1.0 - p))
    return c_I, c_P, abs(c_I) + 15.0 * abs(c_P)


def _apply_pauli(qc: QuantumCircuit, q: int, p: str) -> None:
    if p == "X":
        qc.x(q)
    elif p == "Z":
        qc.rz(np.pi, q)
    elif p == "Y":
        qc.rz(np.pi, q)
        qc.x(q)


def count_two_qubit_gates(qc: QuantumCircuit) -> int:
    return sum(1 for inst in qc.data if len(inst.qubits) == 2 and inst.operation.name not in ("barrier",))


def sample_pec_circuit(tqc: QuantumCircuit, p: float, rng: np.random.Generator) -> tuple[QuantumCircuit, float]:
    """Copy of the transpiled circuit with random Pauli insertions after each 2q gate, and the sample sign."""
    c_I, c_P, gamma = quasi_probability(p)
    prob_pauli = abs(c_P) / gamma
    out = tqc.copy_empty_like()
    sign = 1.0
    for inst in tqc.data:
        out.append(inst.operation, inst.qubits, inst.clbits)
        if len(inst.qubits) == 2 and inst.operation.name != "barrier":
            r = rng.random()
            if r < 15 * prob_pauli:
                k = int(r / prob_pauli)  # 0..14 -> one of the 15 non-identity pairs
                pa, pb = PAULIS_1Q[(k + 1) // 4], PAULIS_1Q[(k + 1) % 4]
                qa, qb = (tqc.find_bit(q).index for q in inst.qubits)
                _apply_pauli(out, qa, pa)
                _apply_pauli(out, qb, pb)
                sign *= -1.0 if c_P < 0 else 1.0
    return out, sign


@dataclass
class PECCounts:
    mitigated: dict[str, float]    # pseudo-counts, sum = shots
    raw: dict[str, int]
    gamma_N: float
    n_two_qubit: int
    per_chunk: list[dict[str, float]]
    failed: bool = False           # identity estimate unusable (too few samples for gamma^N): raw counts returned


def pec_counts(tqc: QuantumCircuit, p: float, shots: int, n_samples: int, backend: Backend, rng: np.random.Generator,
               n_chunks: int = 8) -> PECCounts:
    """Mitigated bitstring distribution for one transpiled circuit."""
    c_I, c_P, gamma = quasi_probability(p)
    N = count_two_qubit_gates(tqc)
    gamma_N = gamma**N
    shots_per_sample = max(1, shots // n_samples)
    sim = backend.simulator()
    circs, signs = [], []
    for _ in range(n_samples):
        c, s = sample_pec_circuit(tqc, p, rng)
        circs.append(c)
        signs.append(s)
    raw_res = sim.run([tqc], shots=shots, seed_simulator=backend.seed).result()
    raw = raw_res.get_counts(0)
    res = sim.run(circs, shots=shots_per_sample, seed_simulator=backend.seed + 1).result()
    acc: dict[str, float] = {}
    chunks: list[dict[str, float]] = [dict() for _ in range(n_chunks)]
    for i, s in enumerate(signs):
        counts = res.get_counts(i)
        for k, v in counts.items():
            w = s * v / shots_per_sample
            acc[k] = acc.get(k, 0.0) + w
            chunks[i % n_chunks][k] = chunks[i % n_chunks].get(k, 0.0) + w

    def _finalise(d: dict[str, float], n: int, renormalise: bool) -> tuple[dict[str, float], bool]:
        """gamma^N <sign * indicator>. The full estimate is renormalised by the PEC estimate of the
        identity (= 1 in expectation); if that estimate is not within a factor 2 of 1 the sample is
        too small for this gamma^N, the raw distribution is returned and the circuit flagged.
        Chunk estimates (used only for the spread) keep the theoretical normalisation."""
        prob = {k: gamma_N * v / n for k, v in d.items()}
        tot = sum(prob.values())
        if not renormalise:
            return {k: shots * v for k, v in prob.items()}, False
        if not (0.5 < tot < 2.0):
            return {k: float(v) for k, v in raw.items()}, True
        return {k: shots * v / tot for k, v in prob.items()}, False

    per_chunk = [_finalise(chunks[j], max(1, sum(1 for i in range(n_samples) if i % n_chunks == j)), False)[0] for j in range(n_chunks)]
    mitigated, failed = _finalise(acc, n_samples, True)
    return PECCounts(mitigated, raw, gamma_N, N, per_chunk, failed)


@dataclass
class PECResult:
    route: Route
    cfg: RouteConfig
    p_learned: float
    raw: np.ndarray                 # (n_theta,)
    mitigated: np.ndarray           # (n_theta,)
    chunk_curves: np.ndarray        # (n_chunks, n_theta) mitigated curves from disjoint sample subsets
    gamma_N_max: float
    n_two_qubit_max: int
    total_two_qubit_gates: int
    total_shots: int
    failed_fraction: float = 0.0


def run_route_pec(route: Route, params: RadicalPairParams, cfg: RouteConfig, shots: int, n_samples: int, backend: Backend,
                  p_learned: float, thetas: np.ndarray | None = None, seed: int = 0, log=None) -> PECResult:
    rng = np.random.default_rng(seed)
    th = params.thetas if thetas is None else thetas
    cfgs = nuclear_configs(params.n_nuclei)
    raw = np.zeros((len(th), len(cfgs)))
    mit = np.zeros_like(raw)
    n_chunks = 8
    chunk = np.zeros((n_chunks, len(th), len(cfgs)))
    gmax, nmax, tot2q, totshots = 0.0, 0, 0, 0
    n_fail = n_circ = 0
    for a, theta in enumerate(th):
        for b, c in enumerate(cfgs):
            tqcs = backend.transpile(route_circuits(route, params, float(theta), cfg, c))
            pcs = [pec_counts(t, p_learned, shots, n_samples, backend, rng, n_chunks) for t in tqcs]
            raw[a, b] = estimate_from_counts(route, params, cfg, [pc.raw for pc in pcs])
            mit[a, b] = estimate_from_counts(route, params, cfg, [pc.mitigated for pc in pcs])
            for j in range(n_chunks):
                chunk[j, a, b] = estimate_from_counts(route, params, cfg, [pc.per_chunk[j] for pc in pcs])
            n_fail += sum(pc.failed for pc in pcs)
            n_circ += len(pcs)
            gmax = max(gmax, max(pc.gamma_N for pc in pcs))
            nmax = max(nmax, max(pc.n_two_qubit for pc in pcs))
            tot2q += sum(pc.n_two_qubit for pc in pcs) * (n_samples + 1)
            totshots += len(pcs) * shots * 2
        if log is not None:
            log("pec_theta", route=route, theta=float(theta), raw=float(raw[a].mean()), mitigated=float(mit[a].mean()))
    return PECResult(route, cfg, p_learned, raw.mean(axis=1), mit.mean(axis=1), chunk.mean(axis=2), gmax, nmax, tot2q, totshots, n_fail / max(n_circ, 1))
