"""Generate every figure and Table 1 of the paper from the files in results/.

    python -m rpbench.figures.make_figures [--only fig2 fig3 ...]

A figure is skipped (with a note) when its data are missing. Outputs: figures/fig*.{png,pdf}, table1_simulator.{md,csv}.
"""
from __future__ import annotations

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from rpbench.figures import style
from rpbench.figures.overview import overview
from rpbench.results import REPO_ROOT, RESULTS_ROOT
from rpbench.io_hdf5 import load_results
from rpbench.params import default_params

OUT = REPO_ROOT / "figures"
ROUTES = ("haberkorn", "quantum_jump", "post_selection")


def _load(phase: int) -> dict | None:
    p = RESULTS_ROOT / f"phase{phase}" / (f"phase{phase}.h5" if phase != 1 else "exact_yield.h5")
    return load_results(p) if p.exists() else None


# ------------------------------------------------------------------------------------------
def fig1() -> list[str]:
    """Physics schematic + qubit mapping + 4-qubit circuit + exact anisotropy curve."""
    from qiskit import QuantumCircuit
    from rpbench.circuits.encoding import QubitLayout, prepare_initial_state
    from rpbench.circuits.routes import _no_jump_check, jump_angles, RouteConfig
    from rpbench.circuits.trotter import hamiltonian_terms, trotter_step

    p = default_params()
    fig = plt.figure(figsize=(9.0, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.8], hspace=0.4, wspace=0.35)

    # (a) schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    ax.set_title("(a) radical pair in a tilted field")
    for x, name, col in ((0.3, "S$_1$", style.SERIES[0]), (1.7, "S$_2$", style.SERIES[0])):
        ax.add_patch(Circle((x, 1.0), 0.22, color=col, alpha=0.9))
        ax.text(x, 1.0, name, ha="center", va="center", color="white", fontsize=9)
    for i, (dx, dy) in enumerate(((-0.35, 0.55), (0.35, 0.55))):
        ax.add_patch(Circle((0.3 + dx, 1.0 + dy), 0.13, color=style.SERIES[2]))
        ax.text(0.3 + dx, 1.0 + dy, f"I$_{i + 1}$", ha="center", va="center", color="white", fontsize=7)
        ax.plot([0.3, 0.3 + dx], [1.0, 1.0 + dy], color=style.INK2, lw=1)
    ax.plot([0.52, 1.48], [1.0, 1.0], color=style.INK2, lw=1, ls=":")
    ax.text(1.0, 1.08, "J, D", ha="center", fontsize=8, color=style.INK2)
    th = np.deg2rad(35)
    ax.add_patch(FancyArrowPatch((1.0, 0.15), (1.0 + 0.7 * np.sin(th), 0.15 + 0.7 * np.cos(th)), arrowstyle="-|>", mutation_scale=12, color=style.SERIES[1], lw=1.6))
    ax.plot([1.0, 1.0], [0.15, 0.85], color=style.MUTED, lw=1, ls="--")
    ax.text(1.06, 0.72, r"$\theta$", color=style.SERIES[1])
    ax.text(0.78, 0.35, "A$_{zz}$", ha="right", fontsize=7, color=style.MUTED)
    ax.text(1.6, 0.3, r"$\vec B$", color=style.SERIES[1])
    ax.text(0.0, -0.2, r"S $\to$ product ($k_S$)    T $\to$ product ($k_T$)", fontsize=7.5, color=style.INK2)
    ax.set_xlim(-0.2, 2.3); ax.set_ylim(-0.35, 1.9)

    # (b) qubit mapping
    ax = fig.add_subplot(gs[0, 1]); ax.axis("off"); ax.grid(False)
    ax.set_title("(b) qubit mapping", loc="left")
    rows = [("q0", "electron S$_1$"), ("q1", "electron S$_2$"), ("q2", f"nucleus {p.nuclei[0].name} (anisotropic A)"),
            ("q3", f"nucleus {p.nuclei[1].name} (isotropic A)"), ("q4", "ancilla (routes 2 and 3 only)")]
    for i, (q, d) in enumerate(rows):
        y = 0.9 - 0.18 * i
        ax.text(0.02, y, q, fontsize=8.5, fontweight="bold", transform=ax.transAxes)
        ax.text(0.18, y, d, fontsize=8.5, transform=ax.transAxes, color=style.INK2)
    ax.text(0.02, -0.08, r"$|S\rangle=(|01\rangle-|10\rangle)/\sqrt{2}$ on (q0,q1);" + "\nnuclei averaged over basis states",
            fontsize=7, transform=ax.transAxes, color=style.MUTED)

    # (c) circuit: route 1 as run on hardware -- singlet prep, one Trotter step, singlet-basis readout
    from rpbench.circuits.routes import _measure_electrons
    lay = QubitLayout(p.n_nuclei, 0)
    qc = QuantumCircuit(lay.n_qubits, 2)
    qc.compose(prepare_initial_state(lay, 0), inplace=True)
    qc.barrier()
    qc.compose(trotter_step(hamiltonian_terms(p, 0.6), 0.01, lay), inplace=True)
    qc.barrier()
    _measure_electrons(qc, lay, 0)
    circ_png = OUT / "fig1c_circuit.png"
    OUT.mkdir(parents=True, exist_ok=True)
    cfig = qc.draw("mpl", fold=-1, style={"name": "bw"})
    cfig.savefig(circ_png, dpi=200, bbox_inches="tight")
    plt.close(cfig)
    ax = fig.add_subplot(gs[1, :]); ax.axis("off"); ax.grid(False)
    ax.set_title("(c) route 1 circuit: singlet preparation, one first-order Trotter step, singlet-basis readout of the electron pair", fontsize=8.5)
    ax.imshow(plt.imread(circ_png))

    # (d) exact curve
    ax = fig.add_subplot(gs[0, 2])
    d1 = _load(1)
    if d1 is not None:
        ax.plot(d1["theta_deg"], d1["phi_S_liouville"], color=style.INK, marker="o", ms=3.5)
        V = float(d1["V_exact"])
        ax.set_title(f"(d) exact $\\Phi_S(\\theta)$,  V = {V:.3f}")
    ax.set_xlabel(r"field angle $\theta$ (deg)"); ax.set_ylabel(r"singlet yield $\Phi_S$")
    ax.set_xticks([0, 45, 90, 135, 180])
    return style.save(fig, "fig1_model_mapping_circuit", OUT)


def fig2() -> list[str]:
    d = _load(2)
    if d is None:
        return []
    conv = d["convergence"]
    V_exact = float(d["V_exact"])
    n = np.asarray(conv["n_steps"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for r in ROUTES:
        for key, ls, mk, lab in ((r, "-", "o", style.ROUTE_SHORT[r]), (f"{r}_order2", "--", "s", None)):
            if key not in conv:
                continue
            errV = np.abs(np.asarray(conv[key]["V"]) - V_exact)
            errC = np.asarray(conv[key]["max_abs_curve_error"])
            axes[0].plot(n, np.maximum(errV, 1e-7), marker=mk, ls=ls, ms=4.5, color=style.ROUTE_COLOR[r], label=lab)
            axes[1].plot(np.asarray(conv[key]["two_qubit_gates_per_theta"]), np.maximum(errC, 1e-7), marker=mk, ls=ls, ms=4.5, color=style.ROUTE_COLOR[r])
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], color=style.INK2, ls="-", marker="o", ms=4, label="1st-order Trotter"),
                            Line2D([], [], color=style.INK2, ls="--", marker="s", ms=4, label="2nd-order Trotter")], loc="lower left")
    axes[0].axhline(5e-3, color=style.MUTED, ls="--", lw=1)
    axes[0].text(n[0], 5e-3 * 1.2, r"gate $\varepsilon$", color=style.MUTED, fontsize=7)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xticks(n); axes[0].set_xticklabels([str(int(x)) for x in n]); axes[0].minorticks_off()
    axes[0].set_xlabel("Trotter steps over $T_{max}$"); axes[0].set_ylabel(r"$|V_{Trotter} - V_{exact}|$")
    axes[0].set_title("(a) benchmark score converges")
    axes[0].legend(loc="lower left")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("two-qubit gates per angle (all circuits)"); axes[1].set_ylabel(r"$\max_\theta |\Phi_S - \Phi_S^{exact}|$")
    axes[1].set_title("(b) curve error vs gate budget")
    return style.save(fig, "fig2_trotter_convergence", OUT)


def fig3() -> list[str]:
    d = _load(2)
    if d is None or "shots" not in d:
        return []
    sh = d["shots"]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    markers = {200: "^", 1000: "s", 4000: "o"}
    for r in ROUTES:
        s = sh[r]
        x = np.asarray(s["shot_weighted_two_qubit_gates"])
        y = np.asarray(s["abs_err_V"])
        shots = np.asarray(s["shots"]).astype(int)
        ns = np.asarray(s["n_steps"]).astype(int)
        floor = np.asarray(s["abs_err_V_ideal"])
        for xi, yi, fi, si, ni in zip(x, y, floor, shots, ns):
            ax.scatter(xi, max(yi, 1e-4), marker=markers.get(int(si), "o"), s=28 + 0.12 * ni, color=style.ROUTE_COLOR[r],
                       edgecolor=style.SURFACE, linewidth=1.2, zorder=3)
            # Trotter-only floor (infinite shots) for the same configuration: hollow marker at the same x
            ax.scatter(xi, max(fi, 1e-4), marker=markers.get(int(si), "o"), s=28 + 0.12 * ni, facecolor="none",
                       edgecolor=style.ROUTE_COLOR[r], linewidth=0.9, zorder=2, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("resources: two-qubit gates x shots (per benchmark)")
    ax.set_ylabel(r"$|V - V_{exact}|$")
    ax.set_title("three recombination routes: cost vs accuracy")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=style.ROUTE_COLOR[r], marker="o", ls="", label=style.ROUTE_SHORT[r]) for r in ROUTES]
    handles += [Line2D([], [], color=style.INK2, marker=m, ls="", label=f"{s} shots/circuit") for s, m in markers.items()]
    handles += [Line2D([], [], color=style.INK2, marker="o", markerfacecolor="none", ls="", label="Trotter-only floor (same config)")]
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), ncol=1)
    ax.text(0.02, 0.02, "marker size ~ Trotter steps (50/100/200)", transform=ax.transAxes, fontsize=7, color=style.MUTED)
    return style.save(fig, "fig3_routes_resources_vs_accuracy", OUT)


def fig4() -> list[str]:
    d = _load(4)
    if d is None:
        return []
    devs = list(d["devices"].keys())
    theta = np.asarray(d["theta_deg"])
    exact = np.asarray(d["phi_exact"])
    fig, axes = plt.subplots(2, len(devs), figsize=(3.6 * len(devs), 5.4), squeeze=False, sharex=True)
    for j, dev in enumerate(devs):
        routes = d["devices"][dev]["routes"]
        for i, method in enumerate(("zne", "pec")):
            ax = axes[i, j]
            r = "haberkorn"
            m = routes[r][method]
            ax.plot(theta, exact, color=style.MUTED, lw=1.0, ls=":", label="exact (converged)")
            if "phi_ideal" in m:
                ax.plot(theta, np.asarray(m["phi_ideal"]), color=style.INK, lw=1.2, ls="--", label="Trotter-limited ideal (same circuits)")
            raw = np.asarray(m["phi_per_scale"][0]) if method == "zne" else np.asarray(m["phi_raw"])
            ax.plot(theta, raw, color=style.MITIGATION_COLOR["raw"], marker="o", ms=3, label="raw")
            ax.plot(theta, np.asarray(m["phi_mitigated"]), color=style.MITIGATION_COLOR["ZNE" if method == "zne" else "PEC"], marker="s", ms=3,
                    label=method.upper())
            ax.set_title(f"{dev} model, route 1, {method.upper()} (n_steps={int(m['n_steps'])})\n"
                         f"V: raw {float(m['V_raw']):.3f}, {method.upper()} {float(m['V_mitigated']):.3f}, ideal {float(m['V_ideal_same_cfg']):.3f}", fontsize=8)
            if i == 1:
                ax.set_xlabel(r"$\theta$ (deg)")
            if j == 0:
                ax.set_ylabel(r"$\Phi_S$")
            ax.set_xticks([0, 45, 90, 135, 180])
    axes[0, 0].legend(loc="best")
    fig.suptitle("SIMULATOR (IBM device noise models), route 1. Dashed: Trotter-limited reference of the same circuits.",
                 fontsize=7.5, color=style.SERIES[1])
    fig.tight_layout()
    return style.save(fig, "fig4_phi_theta_raw_zne_pec_simulator", OUT)


MAIN_HW = ["ibm_kingston__minimal_raw", "ibm_fez__minimal", "ibm_fez__fez_avoid23", "ibm_kingston__route1_idle",
           "ibm_kingston__route3_dd_8", "ibm_marrakesh__marrakesh6"]


def fig4_hardware() -> list[str]:
    """Main-text hardware figure: six runs (kingston pass, fez inverted, fez fixed, idle inverted, route 3 pass,
    marrakesh pass); fig4c holds every run."""
    return _fig_hardware("fig4b_phi_theta_hardware", MAIN_HW, ncol=3)


def fig4_hardware_all() -> list[str]:
    return _fig_hardware("fig4c_phi_theta_hardware_all", None, ncol=4)


def _fig_hardware(name: str, keys: list[str] | None, ncol: int) -> list[str]:
    """Real-hardware Phi(theta): raw and ZNE against the exact curve and the Trotter-limited reference."""
    p5 = RESULTS_ROOT / "phase5" / "phase5.h5"
    if not p5.exists():
        return []
    from rpbench.benchmarks.anisotropy_visibility import visibility_fit
    d = load_results(p5)
    backends = [k for k in d.keys() if k.startswith("ibm_")]  # one panel per backend__tier run
    order = ["ibm_fez__fez_avoid23", "ibm_fez__minimal", "ibm_kingston__minimal", "ibm_kingston__minimal_raw",
             "ibm_kingston__route1_r3layout", "ibm_kingston__route1_idle", "ibm_kingston__route3_raw",
             "ibm_kingston__route3_rerun", "ibm_kingston__route1_idle_dd", "ibm_kingston__route3_dd", "ibm_kingston__route3_dd_8",
             "ibm_kingston__route3_dd_8_r2", "ibm_kingston__route3_dd_8_r3", "ibm_kingston__minimal_raw_r2", "ibm_kingston__zne_partial",
             "ibm_marrakesh__marrakesh6"]
    backends = [b for b in order if b in backends] + [b for b in backends if b not in order]
    if keys is not None:
        backends = [b for b in keys if b in backends]
    ncol = min(ncol, len(backends)); nrow = int(np.ceil(len(backends) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.4 * nrow), squeeze=False)
    for ax in axes.ravel()[len(backends):]:
        ax.axis("off")
    for ax, b in zip(axes.ravel(), backends):
        r = d[b]
        theta_deg, ideal, exact = (np.asarray(r[k]) for k in ("theta_deg", "phi_ideal", "phi_exact")); th = np.deg2rad(theta_deg)
        ax.plot(theta_deg, exact, color=style.MUTED, ls=":", lw=1.0, label="exact (converged)")
        ax.plot(theta_deg, ideal, color=style.INK, ls="--", lw=1.2, label="Trotter-limited reference")
        ax.plot(theta_deg, np.asarray(r["phi_raw"]), color=style.MITIGATION_COLOR["raw"], marker="o", ms=4, label="hardware raw")
        ax.plot(theta_deg, np.asarray(r["phi_zne"]), color=style.MITIGATION_COLOR["ZNE"], marker="s", ms=4, label="hardware ZNE")
        sd = float(np.std(np.asarray(r["boot_Vfit_raw"])))
        verdict = "PASS" if bool(r.get("benchmark_pass", False)) else "FAIL (shape)"
        folds = ",".join(f"{x:g}" for x in np.asarray(r["folds"]))
        route_no = {"haberkorn": 1, "quantum_jump": 2, "post_selection": 3}.get(str(r.get("route", "haberkorn")), 1)
        ax.set_title(f"{str(r.get('backend', b))} / {str(r.get('tier', ''))} (route {route_no}, {int(r['n_steps'])} steps, folds {folds})\n"
                     f"V_fit: raw {float(r['V_fit_raw']):.3f} +/- {sd:.3f}, ZNE {float(r['V_fit_zne']):.3f}, ideal {visibility_fit(th, ideal):.3f}; "
                     f"shape corr {float(r.get('shape_corr_raw', float('nan'))):+.2f} -> {verdict}", fontsize=7.5)
        ax.set_xlabel(r"$\theta$ (deg)"); ax.set_ylabel(r"$\Phi_S$"); ax.set_xticks([0, 45, 90, 135, 180])
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("REAL HARDWARE (IBM Quantum)", fontsize=8, color=style.SERIES[1])
    fig.tight_layout()
    return style.save(fig, name, OUT)


def fig7_rb() -> list[str]:
    """Same-day RB survival curves with the fixed-B fits, kingston (idle-failure qubits) and marrakesh."""
    import json
    A = RESULTS_ROOT / "phase5" / "analysis"
    files = [("ibm_kingston 67/68/57/66/59", A / "rb_same_day.json"), ("ibm_marrakesh 87/86/88/97", A / "rb_same_day_rb_marrakesh6.json")]
    files = [(t, f) for t, f in files if f.exists()]
    if not files:
        return []
    fig, axes = plt.subplots(len(files), 2, figsize=(9, 3.2 * len(files)), squeeze=False)
    for row, (title, f) in enumerate(files):
        d = json.loads(f.read_text())
        for col, (kind, n) in enumerate((("1q", 1), ("2q", 2))):
            ax = axes[row, col]
            for i, (key, r) in enumerate(d[kind].items()):
                ms = np.array(r["lengths"]); ps = np.array(r["survival"]); c = style.SERIES[i % len(style.SERIES)]
                ax.plot(ms, ps, "o", ms=4, color=c, label=f"{key}: EPC {r['EPC']:.1e}, per gate {r.get('per_sx_error_est', r.get('per_cz_error_est', 0)):.1e} (cal. {r.get('calibration_sx_error', r.get('calibration_cz_error', 0)):.1e})")
                mm = np.linspace(0, ms.max(), 200); ax.plot(mm, r["A"] * r["alpha"] ** mm + r["B"], "-", lw=1, color=c)
            ax.set_xlabel("Clifford sequence length $m$"); ax.set_ylabel("survival $P(0\\ldots0)$")
            ax.set_title(f"{title}: {'single-qubit' if n == 1 else 'two-qubit'} RB", fontsize=8, loc="left")
            ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    return style.save(fig, "fig7_rb", OUT)


def fig5() -> list[str]:
    d = _load(6)
    if d is None:
        return []
    q = np.asarray(d["n_qubits"])
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    res = d["resources"]
    for r in ROUTES:
        ls = "--" if r == "haberkorn" else "-"   # routes 1 and 3 coincide (same Trotter gates; route 3 adds ancilla rotations only)
        ms = 8 if r == "haberkorn" else 5.5
        axes[0].plot(q, np.asarray(res[r]["two_qubit_gates_per_circuit"]), marker="o", ms=ms, ls=ls, color=style.ROUTE_COLOR[r], label=style.ROUTE_SHORT[r])
        axes[1].plot(q, np.asarray(res[r]["depth"]), marker="o", ms=ms, ls=ls, color=style.ROUTE_COLOR[r])
    axes[0].set_xlabel("system qubits (electrons + nuclei)"); axes[0].set_ylabel("two-qubit gates (deepest circuit, 200 steps)"); axes[0].set_title("(a) gate count")
    axes[0].text(0.98, 0.04, "routes 1 and 3 coincide", transform=axes[0].transAxes, fontsize=7, color=style.MUTED, ha="right")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("qubits"); axes[1].set_ylabel("depth (deepest circuit)"); axes[1].set_title("(b) circuit depth")
    t = np.asarray(d["classical"]["exact_seconds_per_theta"])
    axes[2].plot(q, t, marker="o", color=style.INK, label="measured exact solve")
    fit = d["classical"]
    qq = np.arange(q.min(), int(fit["crossover_qubits_time"]) + 2)
    axes[2].plot(qq, np.exp(float(fit["log_fit_intercept"]) + float(fit["log_fit_slope"]) * qq), ls="--", color=style.MUTED,
                 label=f"exp. fit ({float(fit['log_fit_slope']):.2f}/qubit)")
    axes[2].axhline(float(fit["time_budget_seconds"]), color=style.SERIES[1], lw=1, ls=":")
    axes[2].text(q.min(), float(fit["time_budget_seconds"]) * 1.3, f"budget; crossover ~{int(fit['crossover_qubits_time'])} qubits", fontsize=7, color=style.SERIES[1])
    axes[2].set_yscale("log"); axes[2].set_xlabel("qubits"); axes[2].set_ylabel("seconds per angle"); axes[2].set_title("(c) classical exact solver")
    axes[2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    axes[2].text(0.98, 0.02, "dense limit: ln 8 = 2.08 / qubit", transform=axes[2].transAxes, fontsize=7, color=style.MUTED, ha="right")
    fig.tight_layout()
    return style.save(fig, "fig5_scaling", OUT)


def table1() -> list[str]:
    src = RESULTS_ROOT / "phase4" / "table1_simulator.md"
    d = _load(4)
    if not src.exists() or d is None:
        return []
    from rpbench.benchmarks.anisotropy_visibility import visibility_fit
    OUT.mkdir(parents=True, exist_ok=True)
    theta = np.deg2rad(np.asarray(d["theta_deg"]))
    # companion table: fit-based V (noise-robust) and the shot-noise floor of the range statistic
    lines = ["", "## Companion: fit-based visibility V_fit (even-harmonic least squares; not inflated by estimator noise)", "",
             "V range noise floor = V of the *ideal* curve plus zero-mean noise of the size actually present (raw: binomial shot noise; "
             "mitigated: the measured spread of the mitigated curve about the ideal). A range-statistic V close to its floor is noise, not physics.", "",
             "| device model | route | method | n_steps | V_fit raw | V_fit mitigated | V_fit ideal | V floor (raw shots) | V floor (mitigated spread) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for dev, dres in d["devices"].items():
        for route, rres in dres["routes"].items():
            for method in ("zne", "pec"):
                m = rres[method]
                raw = np.asarray(m["phi_per_scale"])[0] if method == "zne" else np.asarray(m["phi_raw"])
                floor_raw = rres["zne"].get("V_noise_floor_raw_shots", float("nan"))
                floor_mit = m.get("V_noise_floor_zne_spread" if method == "zne" else "V_noise_floor_pec_spread", float("nan"))
                lines.append(f"| {dev} | {route} | {method.upper()} | {int(m['n_steps'])} | {visibility_fit(theta, raw):.4f} | "
                             f"{visibility_fit(theta, np.asarray(m['phi_mitigated'])):.4f} | {visibility_fit(theta, np.asarray(m['phi_ideal'])):.4f} | "
                             f"{float(floor_raw):.4f} | {float(floor_mit):.4f} |")
    import json
    rows = json.loads((RESULTS_ROOT / "phase4" / "metrics.json").read_text())["rows"]
    for r in rows:  # PEC bootstrap intervals that include unphysical resamples are not intervals
        if r["ci_hi"] > 2.0 or r["ci_lo"] < 0.0:
            r["ci_lo"], r["ci_hi"] = float("nan"), float("nan")
    from rpbench.benchmarks.run_phase4 import table1_markdown
    head = "# Table 1 (simulator version): benchmark score V by device model x route x mitigation\n\n"
    note = ("\nCI = 95 % bootstrap (binomial resampling for raw/ZNE; disjoint PEC sample subsets). `nan` = the PEC sample budget was too small "
            "for this gamma^N and the resamples were unphysical. V_ideal is the Trotter-limited value of the same circuit configuration, the "
            "reference any mitigation should reach.\n")
    hw = []
    p5 = RESULTS_ROOT / "phase5" / "metrics.json"
    if p5.exists():
        hrows = json.loads(p5.read_text()).get("rows", [])
        if hrows:
            hw = ["", "## Hardware rows (IBM Quantum)", "",
                  "Benchmark verdict = anisotropy detected (V_fit raw > 3 sigma) AND the angular shape correlates (> 0.5) with the reference; "
                  "V_fit alone is sign-blind.", "",
                  "Rows affected by a known artefact are kept and annotated rather than removed.", "",
                  "| backend | run | route | folds | Phi level raw | V_fit raw | sd | shape corr | V_fit ZNE | sd | V_fit noise-free | benchmark | note |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in hrows:
                route_no = {"haberkorn": 1, "quantum_jump": 2, "post_selection": 3}.get(str(r.get("route", "haberkorn")), 1)
                hw.append(f"| {r['backend']} | {r.get('tier', '')} | {route_no} | {r.get('folds', '')} | {r.get('phi_level_raw', float('nan')):.3f} | {r['V_fit_raw']:.4f} | {r['sd_Vfit_raw']:.4f} | "
                          f"{r.get('shape_corr_raw', float('nan')):+.2f} | {r['V_fit_zne']:.4f} | {r['sd_Vfit_zne']:.4f} | {r['V_fit_ideal']:.4f} | "
                          f"{'PASS' if r.get('benchmark_pass') else 'FAIL'} | {r.get('note', '')} |")
    md = OUT / "table1_simulator.md"
    md.write_text(head + table1_markdown(rows) + "\n" + note + "\n".join(lines) + "\n" + "\n".join(hw) + ("\n" if hw else ""))
    csvp = OUT / "table1_simulator.csv"
    with open(csvp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return [str(md), str(csvp)]


def fig6_calibration() -> list[str]:
    """Same-day calibration of the qubits each hardware run used (relative to the device median at the same
    snapshot) against the verdict, and the readout-corrected V_fit against the raw one."""
    import json
    A = RESULTS_ROOT / "phase5" / "analysis"
    if not (A / "calibration.json").exists() or not (A / "readout_corrected.json").exists():
        return []
    cal = json.loads((A / "calibration.json").read_text()); rc = json.loads((A / "readout_corrected.json").read_text())
    order = ["ibm_fez__minimal", "ibm_fez__fez_avoid23", "ibm_kingston__minimal", "ibm_kingston__zne_partial", "ibm_kingston__minimal_raw",
             "ibm_kingston__minimal_raw_r2", "ibm_kingston__route1_r3layout", "ibm_kingston__route1_idle", "ibm_kingston__route1_idle_dd",
             "ibm_kingston__route3_raw", "ibm_kingston__route3_rerun", "ibm_kingston__route3_dd", "ibm_kingston__route3_dd_8",
             "ibm_kingston__route3_dd_8_r2", "ibm_kingston__route3_dd_8_r3"]
    keys = [k for k in order if k in cal and k in rc] + [k for k in cal if k not in order and k in rc]
    labels = [k.replace("ibm_", "").replace("__", "\n") for k in keys]
    x = np.arange(len(keys))
    passed = np.array([rc[k]["pass_raw"] for k in keys])
    col = np.where(passed, style.SERIES[2], style.SERIES[1])

    def ratio(k: str, metric: str) -> float:
        r = cal[k]; pq = r["per_qubit"]; dm = r["device_median"]
        if metric == "2q":
            e = [v["error"] for v in r["per_edge"].values() if v.get("error") is not None]
            return max(e) / dm["gate_2q_error"] if e and dm.get("gate_2q_error") else np.nan
        v = [q[metric] for q in pq.values() if q.get(metric) is not None]
        d = dm.get(metric.replace("T1_us", "T1_us").replace("T2_us", "T2_us"), dm.get(metric))
        if metric == "readout_error":
            return max(v) / d if v and d else np.nan
        return (np.median(v) / d) if v and d else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    marks = {"readout_error": ("readout error, worst used qubit", "o"), "2q": ("two-qubit gate error, worst used edge", "s"),
             "T1_us": (r"$T_1$, median of used qubits", "^"), "T2_us": (r"$T_2$, median of used qubits", "v")}
    for i, (metric, (lab, m)) in enumerate(marks.items()):
        vals = np.array([ratio(k, metric) for k in keys])
        ax.scatter(x + (i - 1.5) * 0.14, vals, marker=m, s=28, c=col, edgecolor=style.INK, linewidth=0.4, label=lab, zorder=3)
    ax.axhline(1.0, color=style.MUTED, lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylabel("used qubits / device median\n(same calibration snapshot)")
    from matplotlib.ticker import NullFormatter
    ax.set_yticks([0.5, 1, 2]); ax.set_yticklabels(["0.5", "1", "2"]); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=6.5)
    for xi, p in zip(x, passed):
        ax.text(xi, ax.get_ylim()[1] * 0.85, "P" if p else "F", ha="center", va="top", fontsize=7, color=style.SERIES[2] if p else style.SERIES[1], fontweight="bold")
    leg = ax.legend(fontsize=6.5, loc="lower left", ncol=2, frameon=False)
    for h in leg.legend_handles:
        h.set_color(style.MUTED)
    ax.set_title("(a) same-day calibration of the qubits used; P/F = benchmark verdict", fontsize=8, loc="left")
    ax = axes[1]
    vr = np.array([rc[k]["V_fit_raw"] for k in keys]); vc = np.array([rc[k]["V_fit_corrected"] for k in keys])
    sr = np.array([rc[k]["sd_Vfit_raw"] for k in keys]); sc = np.array([rc[k]["sd_Vfit_corrected"] for k in keys])
    ax.errorbar(vr, vc, xerr=sr, yerr=sc, fmt="none", ecolor=style.MUTED, elinewidth=0.6, capsize=0, zorder=2)
    ax.scatter(vr, vc, c=col, s=26, edgecolor=style.INK, linewidth=0.4, zorder=3)
    lim = [0, max(vr.max(), vc.max()) * 1.15]
    ax.plot(lim, lim, color=style.INK, lw=0.8, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"$V_\mathrm{fit}$ raw"); ax.set_ylabel(r"$V_\mathrm{fit}$ readout-corrected")
    ax.set_title("(b) readout correction from the same calibration", fontsize=8, loc="left")
    fig.tight_layout()
    return style.save(fig, "fig6_calibration", OUT)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    style.setup()
    makers = {"fig0": overview, "fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig4b": fig4_hardware, "fig4c": fig4_hardware_all, "fig5": fig5, "fig6": fig6_calibration, "fig7": fig7_rb, "table1": table1}
    for name, fn in makers.items():
        if a.only and name not in a.only:
            continue
        out = fn()
        print(f"{name}: {'skipped (no data yet)' if not out else ', '.join(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
