"""Mirror symmetry Phi(theta) = Phi(pi - theta) under noise, on the numpy circuit engine.

Claim used by the sign-aware verdict (paper Sec. 3): a noise channel that commutes with the pi rotation about x
of all spins (U_x) preserves the mirror symmetry of the yield curve exactly; a coherent single-qubit Z (or Y)
rotation does not commute with U_x and breaks it. Pauli channels and depolarising noise are U_x-covariant
(U_x maps X -> X, Y -> -Y, Z -> -Z, and a Pauli channel's Kraus set is invariant under these sign flips)."""
from __future__ import annotations

import numpy as np

from rpbench.circuits import engine
from rpbench.circuits.routes import RouteConfig, hamiltonian_terms, route1_yield_from_grid
from rpbench.classical.exact_solver import singlet_yield
from rpbench.params import default_hamiltonian_path, load_params


def _curve(params, cfg, per_step, thetas, rng_seed=0):
    """Route-1 yield curve with a per-step channel `per_step(rho_batch)` applied as a mixture of unitaries
    (Pauli channel) or a fixed unitary (coherent error); density matrices are avoided by averaging trajectories."""
    n = 2 + params.n_nuclei
    grid = cfg.grid(); times = cfg.times(params); dt = cfg.dt(params)
    out = []
    for th in thetas:
        terms = hamiltonian_terms(params, th)
        acc = np.zeros(len(grid))
        trajectories = per_step.trajectories
        for tr in range(trajectories):
            rng = np.random.default_rng(1000 * rng_seed + tr)
            psi = engine.initial_batch(params.n_nuclei, list(range(2**params.n_nuclei)))
            p = [engine.singlet_probability(psi, n).mean()]
            for j in range(1, cfg.n_steps + 1):
                psi = engine.apply_trotter_step(psi, n, terms, dt, 1)
                psi = per_step(psi, n, rng)
                if j in grid:
                    p.append(engine.singlet_probability(psi, n).mean())
            acc += np.array(p)
        out.append(route1_yield_from_grid(params, times, acc / trajectories))
    return np.array(out)


class PauliChannel:
    """Each qubit independently suffers X, Y or Z with probability p/3 each, per step (depolarising-like)."""
    trajectories = 64

    def __init__(self, p: float):
        self.p = p

    def __call__(self, psi, n, rng):
        for q in range(n):
            u = rng.random()
            if u < self.p:
                psi = engine.apply_pauli(psi, n, q, "XYZ"[int(rng.integers(3))])
        return psi


class CoherentZ:
    trajectories = 1
    axis = "Z"

    def __init__(self, phi: float, q: int = 0):
        self.phi, self.q = phi, q

    def __call__(self, psi, n, rng):
        lbl = ["I"] * n; lbl[n - 1 - self.q] = self.axis
        return engine.apply_rotation(psi, n, "".join(lbl), self.phi)


class CoherentX(CoherentZ):
    axis = "X"


def test_pauli_channel_preserves_mirror_symmetry_and_coherent_z_breaks_it():
    params = load_params(default_hamiltonian_path())
    cfg = RouteConfig.for_grid(8, 4)
    thetas = np.deg2rad(np.array([20.0, 60.0, 120.0, 160.0]))  # two mirror pairs
    exact = np.array([singlet_yield(params, float(t)).phi_S for t in thetas])
    assert abs(exact[0] - exact[3]) < 1e-12 and abs(exact[1] - exact[2]) < 1e-12

    noisy = _curve(params, cfg, PauliChannel(0.05), thetas)
    # trajectory sampling is the only asymmetry source; the mirror pairs share the same random streams, so the
    # Pauli channel realisations are identical for theta and pi - theta and the symmetry holds to round-off
    assert abs(noisy[0] - noisy[3]) < 1e-10 and abs(noisy[1] - noisy[2]) < 1e-10
    # and the channel did something: the contrast shrank
    assert (noisy.max() - noisy.min()) < (exact.max() - exact.min())

    coh = _curve(params, cfg, CoherentZ(0.3, q=0), thetas)
    assert abs(coh[0] - coh[3]) > 1e-3 or abs(coh[1] - coh[2]) > 1e-3


def test_coherent_x_keeps_the_symmetry_and_still_inverts_the_curve():
    """An X rotation commutes with U_x, so the symmetry test cannot see it, yet it reverses the modulation."""
    params = load_params(default_hamiltonian_path())
    cfg = RouteConfig.for_grid(16, 4)
    thetas = np.linspace(0.0, np.pi, 10)
    ref = _curve(params, cfg, CoherentX(0.0), thetas)
    bad = _curve(params, cfg, CoherentX(0.3, q=0), thetas)
    assert np.abs(bad - bad[::-1]).max() < 1e-12
    assert np.corrcoef(ref, bad)[0, 1] < -0.5
