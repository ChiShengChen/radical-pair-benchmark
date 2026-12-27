"""Ground truth: exact singlet yield Phi_S(theta) of the Haberkorn radical pair.

Haberkorn master equation   drho/dt = -i[H, rho] - {K, rho},   K = k_S/2 P_S + k_T/2 P_T
Singlet yield               Phi_S = k_S \\int_0^inf Tr[P_S rho(t)] dt = k_S Tr[P_S X],
where X = \\int rho dt is the *exact* solution of a linear problem (no time stepping):

  method "liouville": vec(X) = -L^{-1} vec(rho0) with the Liouvillian L on 4^n dims
                      (sparse LU). Exact diagonalisation-free Liouville-space solve;
                      practical up to 6 spins (4096-dim Liouville space).
  method "sylvester": (iH + K) X + X (iH + K)^dag = rho0 on 2^n dims, solved with one
                      complex Schur decomposition + LAPACK ztrsyl. Mathematically the
                      same equation; O(8^n) instead of O(64^n), so it is the method for
                      the 8- and 12-qubit scaling runs.
  method "eig":       one dense eigendecomposition of H_eff, then Phi_S = k_S sum over nuclear basis
                      states of a quadratic form (singlet_yield_pure_states). Same O(8^n) class but the
                      LAPACK kernels scale better than ztrsyl at 4096 dims (12 qubits: ~5 min vs ~40 min
                      per angle), so it is the method for the largest scale.
  method "mesolve":   QuTiP time integration of the same superoperator, with Phi_S from
                      quadrature of Tr[P_S rho(t)]. Independent code path used as a
                      cross-check (integrator-limited accuracy, ~1e-6).

The three agree to ~1e-10 on the 4-qubit model (see classical/integrity.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rpbench.classical.spin_ops import (hamiltonian, haberkorn_K, initial_pure_states, initial_state,
                                singlet_projector, triplet_projector)
from rpbench.params import RadicalPairParams

Method = Literal["auto", "liouville", "sylvester", "eig", "mesolve"]


@dataclass
class YieldResult:
    theta: float
    phi_S: float
    phi_T: float
    method: str
    seconds: float


def _vec(m: np.ndarray) -> np.ndarray:
    return np.asarray(m).reshape(-1, order="F")  # column stacking


def _unvec(v: np.ndarray, n: int) -> np.ndarray:
    return v.reshape((n, n), order="F")


def liouvillian(H: sp.csr_matrix, K: sp.csr_matrix) -> sp.csr_matrix:
    """L such that d vec(rho)/dt = L vec(rho), column-stacking convention."""
    d = H.shape[0]
    I = sp.identity(d, dtype=complex, format="csr")
    L = -1j * (sp.kron(I, H) - sp.kron(H.T, I)) - (sp.kron(I, K) + sp.kron(K.T, I))
    return L.tocsr()


def _solve_liouville(H: sp.csr_matrix, K: sp.csr_matrix, rho0: np.ndarray) -> np.ndarray:
    L = liouvillian(H, K).tocsc()
    x = spla.spsolve(L, -_vec(rho0))
    return _unvec(np.asarray(x), H.shape[0])


def _solve_sylvester(H: np.ndarray, K: np.ndarray, rho0: np.ndarray) -> np.ndarray:
    """Solve A X + X A^dag = rho0 with A = iH + K via one Schur decomposition + ztrsyl."""
    A = 1j * H + K
    T, U = sla.schur(A, output="complex")
    C = U.conj().T @ rho0 @ U
    from scipy.linalg import lapack
    Y, scale, info = lapack.ztrsyl(T, T, C, trana="N", tranb="C", isgn=1)
    if info < 0:
        raise RuntimeError(f"ztrsyl failed, info={info}")
    return (U @ Y @ U.conj().T) / scale


def integrated_state(params: RadicalPairParams, theta: float, method: Method = "auto") -> tuple[np.ndarray, str]:
    """X = int_0^inf rho(t) dt (matrix) and the method actually used."""
    n = params.n_spins
    H = hamiltonian(params, theta)
    K = haberkorn_K(params)
    rho0 = initial_state(params).toarray()
    if method == "auto":
        method = "liouville" if n <= 5 else ("sylvester" if n <= 10 else "eig")
    if method == "eig":
        raise ValueError("eig computes yields, not the integrated state; call singlet_yield")
    if method == "liouville":
        return _solve_liouville(H, K, rho0), method
    if method == "sylvester":
        return _solve_sylvester(H.toarray(), K.toarray(), rho0), method
    raise ValueError(method)


def singlet_yield(params: RadicalPairParams, theta: float, method: Method = "auto") -> YieldResult:
    t0 = time.perf_counter()
    if method == "mesolve":
        phi_S, phi_T = _yield_mesolve(params, theta)
        return YieldResult(theta, phi_S, phi_T, "mesolve", time.perf_counter() - t0)
    if method == "eig" or (method == "auto" and params.n_spins > 10):
        phi_S = float(singlet_yield_pure_states(params, theta, list(range(2**params.n_nuclei))).mean())
        return YieldResult(theta, phi_S, 1.0 - phi_S, "eig", time.perf_counter() - t0)
    X, used = integrated_state(params, theta, method)
    n = params.n_spins
    phi_S = float(np.real(np.trace(singlet_projector(n).toarray() @ X))) * params.k_S
    phi_T = float(np.real(np.trace(triplet_projector(n).toarray() @ X))) * params.k_T
    return YieldResult(theta, phi_S, phi_T, used, time.perf_counter() - t0)


def sweep(params: RadicalPairParams, method: Method = "auto", thetas: np.ndarray | None = None) -> list[YieldResult]:
    th = params.thetas if thetas is None else thetas
    return [singlet_yield(params, float(t), method) for t in th]


def phi_curve(params: RadicalPairParams, method: Method = "auto") -> np.ndarray:
    return np.array([r.phi_S for r in sweep(params, method)])


# ---- time-resolved quantities (for comparing against circuit routes) ----------------
def effective_hamiltonian(params: RadicalPairParams, theta: float) -> np.ndarray:
    return hamiltonian(params, theta).toarray() - 1j * haberkorn_K(params).toarray()


def unnormalised_singlet_trace(params: RadicalPairParams, theta: float, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (Tr[P_S rho~(t)], Tr[rho~(t)]) along `times` for the un-normalised Haberkorn state
    rho~(t) = e^{-iH_eff t} rho0 e^{+iH_eff^dag t}, via eigendecomposition of H_eff."""
    Heff = effective_hamiltonian(params, theta)
    lam, V = np.linalg.eig(Heff)
    Vinv = np.linalg.inv(V)
    psi0 = initial_pure_states(params)               # (2^n, 2^m)
    c0 = Vinv @ psi0                                  # eigenbasis amplitudes
    PS = singlet_projector(params.n_spins).toarray()
    PSV = PS @ V
    pS = np.empty(len(times))
    norm = np.empty(len(times))
    w = 1.0 / psi0.shape[1]
    for j, t in enumerate(times):
        c = c0 * np.exp(-1j * lam * t)[:, None]
        psi = V @ c
        pS[j] = w * float(np.real(np.sum(np.conj(psi) * (PSV @ c))))
        norm[j] = w * float(np.real(np.sum(np.abs(psi) ** 2)))
    return pS, norm


def _yield_mesolve(params: RadicalPairParams, theta: float, t_final_lifetimes: float = 30.0, n_t: int = 6001) -> tuple[float, float]:
    """QuTiP integration of the Haberkorn superoperator. Sparse Qobj data throughout: a dense
    4-qubit Liouvillian would be a 65536 x 65536 array."""
    import qutip as qt
    n = params.n_spins
    H = qt.Qobj(hamiltonian(params, theta))
    K = qt.Qobj(haberkorn_K(params))
    L = qt.liouvillian(H) - qt.spre(K) - qt.spost(K)
    rho0 = qt.Qobj(initial_state(params))
    PS = qt.Qobj(singlet_projector(n))
    PT = qt.Qobj(triplet_projector(n))
    tf = t_final_lifetimes / min(params.k_S, params.k_T)
    times = np.linspace(0.0, tf, n_t)
    res = qt.mesolve(L, rho0, times, e_ops=[PS, PT], options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 10**7, "normalize_output": False})
    pS = np.real(res.expect[0])
    pT = np.real(res.expect[1])
    from scipy.integrate import simpson
    return params.k_S * float(simpson(pS, x=times)), params.k_T * float(simpson(pT, x=times))


def singlet_yield_pure_states(params: RadicalPairParams, theta: float, configs: list[int]) -> np.ndarray:
    """Exact Phi_S for each singlet-born pure initial state |S>|config>, via one eigendecomposition
    of H_eff: Phi_m = k_S sum_ab c_a c_b^* (V^dag P_S V)_ba / (i (lambda_a - lambda_b^*)).
    The mean over all 2^m configs equals singlet_yield(...).phi_S (tested); the mean over a
    sampled subset is the exact reference for circuit evaluations on the same subset."""
    Heff = effective_hamiltonian(params, theta)
    lam, V = np.linalg.eig(Heff)
    Vinv = np.linalg.inv(V)
    psi0 = initial_pure_states(params)[:, configs]
    C = Vinv @ psi0                                    # (N, n_cfg)
    M = V.conj().T @ singlet_projector(params.n_spins).toarray() @ V
    D = 1j * (lam[:, None] - np.conj(lam)[None, :])    # D_ab
    W = M.T / D                                        # W_ab = M_ba / D_ab
    phi = np.einsum("am,ab,bm->m", np.conj(C), W, C)
    return params.k_S * np.real(phi)
