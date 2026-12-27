"""Phase 1 integrity checks: the exact solver against closed forms and against itself.

``check_rp_exact_solution`` is the deterministic check of the exact solver. It fails the
phase if any blocker is violated; nothing downstream may consume Phi_S(theta) then.
"""
from __future__ import annotations

import numpy as np

from rpbench.classical import analytic
from rpbench.classical.exact_solver import Method, phi_curve, singlet_yield, sweep
from rpbench.results import Check
from rpbench.params import ElectronSpec, NucleusSpec, RadicalPairParams, default_params

TOL_ANALYTIC = 1e-6
TOL_METHODS = 1e-8
TOL_FLAT = 1e-9
TOL_MESOLVE = 1e-5
METHODS: tuple[Method, ...] = ("liouville", "sylvester")


def _base(**over: object) -> RadicalPairParams:
    p = default_params().model_dump()
    p.update(over)
    return RadicalPairParams.model_validate(p)


def _delta_g_params(delta_mT: float, k_S: float, k_T: float) -> RadicalPairParams:
    """No nuclei; S2 carries a g-shift so that w1 - w2 = -gamma_e * g_shift * B."""
    B = 1.0
    return _base(name="delta_g", field={"B_mT": B, "theta": {"n": 15}}, nuclei=[],
                 electrons=[ElectronSpec(name="S1").model_dump(),
                            ElectronSpec(name="S2", g_shift=-delta_mT / B).model_dump()],
                 exchange_J_mT=0.0, dipolar_D_mT=0.0,
                 recombination={"k_S_per_us": k_S, "k_T_per_us": k_T})


def _one_nucleus_zero_field_params(a_mT: float, k: float) -> RadicalPairParams:
    return _base(name="one_nuc_B0", field={"B_mT": 0.0, "theta": {"n": 15}},
                 nuclei=[NucleusSpec(name="H", electron=0, A_mT=(a_mT, a_mT, a_mT)).model_dump()],
                 exchange_J_mT=0.0, dipolar_D_mT=0.0,
                 recombination={"k_S_per_us": k, "k_T_per_us": k})


def check_rp_exact_solution(params: RadicalPairParams | None = None) -> list[Check]:
    params = params or default_params()
    checks: list[Check] = []

    # (a) Delta-g closed form, both methods, including k_S != k_T
    worst = 0.0
    for delta_mT, kS, kT in [(0.0, 5.0, 5.0), (0.05, 10.0, 10.0), (0.2, 3.0, 30.0), (1.0, 50.0, 7.0)]:
        p = _delta_g_params(delta_mT, kS, kT)
        delta = p.omega[0] - p.omega[1]
        ref = analytic.phi_s_delta_g(delta, kS, kT)
        for method in METHODS:
            got = singlet_yield(p, 0.3, method=method).phi_S  # theta is irrelevant without hyperfine
            worst = max(worst, abs(got - ref))
    checks.append(Check(name="analytic_delta_g_limit", passed=worst < TOL_ANALYTIC, measured=worst,
                        threshold=TOL_ANALYTIC, detail="Phi_S vs closed form for the Delta-g mechanism (J=D=0, no nuclei), k_S != k_T included"))

    # (b) one isotropic nucleus at zero field
    worst = 0.0
    for a_mT, k in [(0.5, 20.0), (1.0, 1.0), (0.1, 100.0)]:
        p = _one_nucleus_zero_field_params(a_mT, k)
        a = p.hyperfine_rad_per_us[0][0]
        ref = analytic.phi_s_one_nucleus_zero_field(a, k)
        for method in METHODS:
            got = singlet_yield(p, 0.7, method=method).phi_S
            worst = max(worst, abs(got - ref))
    checks.append(Check(name="analytic_one_nucleus_zero_field", passed=worst < TOL_ANALYTIC, measured=worst,
                        threshold=TOL_ANALYTIC, detail="Phi_S vs 5/8 + 3/8 k^2/(k^2+a^2) (one nucleus, B=0, J=D=0)"))

    # (c) conservation Phi_S + Phi_T = 1 on the working model
    res = sweep(params)
    worst = max(abs(r.phi_S + r.phi_T - 1.0) for r in res)
    checks.append(Check(name="yield_conservation", passed=worst < TOL_METHODS, measured=worst, threshold=TOL_METHODS,
                        detail="Phi_S + Phi_T = 1 across the theta sweep"))

    # (d) no field -> no angle dependence, even with an anisotropic tensor
    p0 = _base(field={"B_mT": 0.0, "theta": {"n": 15}})
    c0 = phi_curve(p0)
    flat = float(np.max(c0) - np.min(c0))
    checks.append(Check(name="flat_sweep_at_zero_field", passed=flat < TOL_FLAT, measured=flat, threshold=TOL_FLAT,
                        detail="Phi_S(theta) must be constant when B = 0"))

    # (e) isotropic tensors -> no angle dependence
    iso = [NucleusSpec(name=n.name, electron=n.electron, A_mT=(n.A_mT[2],) * 3).model_dump() for n in params.nuclei]
    piso = _base(nuclei=iso)
    ciso = phi_curve(piso)
    flat_iso = float(np.max(ciso) - np.min(ciso))
    checks.append(Check(name="flat_sweep_isotropic_hyperfine", passed=flat_iso < TOL_FLAT, measured=flat_iso, threshold=TOL_FLAT,
                        detail="a scalar hyperfine coupling gives no anisotropy (this is why A must be a tensor)"))

    # (f) mirror symmetry theta -> pi - theta (pi rotation about x leaves H's form invariant)
    curve = np.array([r.phi_S for r in res])
    mirror = float(np.max(np.abs(curve - curve[::-1])))
    checks.append(Check(name="mirror_symmetry_theta", passed=mirror < TOL_METHODS, measured=mirror, threshold=TOL_METHODS,
                        detail="Phi_S(theta) = Phi_S(pi - theta) for a diagonal tensor with the field in the xz plane"))

    # (g) the two exact methods agree
    diff = float(np.max(np.abs(phi_curve(params, "liouville") - phi_curve(params, "sylvester"))))
    checks.append(Check(name="liouville_vs_sylvester", passed=diff < TOL_METHODS, measured=diff, threshold=TOL_METHODS,
                        detail="Liouville-space sparse solve vs Hilbert-space Sylvester solve"))

    # (h) independent time-integration cross-check (QuTiP mesolve), integrator-limited
    th = float(params.thetas[3])
    d_me = abs(singlet_yield(params, th, "mesolve").phi_S - singlet_yield(params, th, "liouville").phi_S)
    checks.append(Check(name="mesolve_cross_check", passed=d_me < TOL_MESOLVE, measured=d_me, threshold=TOL_MESOLVE,
                        severity="warning", detail="QuTiP mesolve + quadrature vs exact linear solve at one theta"))

    # (i) the working model actually has an anisotropy to measure
    V = (curve.max() - curve.min()) / curve.mean()
    checks.append(Check(name="anisotropy_present", passed=V > 0.01, measured=V, threshold=0.01, comparison=">",
                        detail="anisotropy visibility of the exact curve; a degenerate model cannot be a benchmark"))
    return checks
