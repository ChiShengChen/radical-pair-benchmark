"""Same-day calibration of the qubits each hardware run used, and a readout correction built from it.

Neither command costs QPU time. IBM keeps the calibration history, so ``backend.properties(datetime=t)``
returns the snapshot that was in force when a job was submitted.

    python -m rpbench.hardware.calibration readout    # readout_corrected.json / .md (offline)
    python -m rpbench.hardware.calibration fetch      # calibration.json / .md for runs that have none (needs an IBM account)

``fetch`` records, for every run, the physical qubits of the deepest circuit, their T1, T2, readout
assignment errors and single-qubit gate error, the two-qubit gate error of every edge the circuit uses,
and the device-wide medians of the same quantities, all at the calibration in force at submission.

``readout`` applies the tensor-product readout correction (one 2x2 assignment matrix per measured
qubit, inverted) to the stored counts of every circuit and re-scores the run with the same decode and
the same verdict as the raw analysis. The correction is linear, so the corrected per-time quantity is a
fixed weight vector over bitstrings; bootstrap resampling of the raw counts then costs nothing extra.
Mid-circuit measurements (route 3) are corrected with the ancilla's assignment matrix, once per check.
Negative corrected probabilities are kept (they are the usual price of matrix inversion and are small
here); the kept fraction is reported before and after.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
from typing import Any

import numpy as np

from rpbench.benchmarks.anisotropy_visibility import visibility_fit
from rpbench.circuits.routes import RouteConfig, ideal_yield
from rpbench.classical.exact_solver import singlet_yield
from rpbench.hardware.dataset import load_circuits, load_run, run_keys
from rpbench.hardware.decode import quantities, route_of, yields
from rpbench.hardware.run_hardware import _service, configs_for, params_for
from rpbench.results import RESULTS_ROOT

A = RESULTS_ROOT / "phase5" / "analysis"
CAL = A / "calibration.json"
OUT = A / "readout_corrected.json"

TWO_Q = ("cz", "ecr", "cx")
ONE_Q = ("sx", "x", "rx")


# ---------------------------------------------------------------------------------------
# circuit structure
# ---------------------------------------------------------------------------------------
def deepest_index(run: dict[str, Any]) -> int:
    grid = [r["grid_index"] for r in run["circuits"]]
    return grid.index(max(grid))


def circuit_qubits_edges(qc: Any) -> tuple[list[int], list[tuple[int, int]]]:
    qubits: set[int] = set()
    edges: set[tuple[int, int]] = set()
    for inst in qc.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        idx = [qc.find_bit(q).index for q in inst.qubits]
        qubits.update(idx)
        if len(idx) == 2:
            edges.add((min(idx), max(idx)))
    return sorted(qubits), sorted(edges)


# ---------------------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------------------
def _qubit_record(props: Any, q: int) -> dict[str, float | None]:
    def get(name: str) -> float | None:
        try:
            return float(props.qubit_property(q, name)[0])
        except Exception:
            return None
    rec = {"T1_us": get("T1"), "T2_us": get("T2"), "readout_error": get("readout_error"),
           "prob_meas1_prep0": get("prob_meas1_prep0"), "prob_meas0_prep1": get("prob_meas0_prep1")}
    for k in ("T1_us", "T2_us"):
        v = rec[k]
        if v is not None:
            rec[k] = v * 1e6
    for g in ONE_Q:
        try:
            rec["gate_1q_error"] = float(props.gate_error(g, q)); rec["gate_1q"] = g  # type: ignore[assignment]
            break
        except Exception:
            continue
    return rec


def _edge_error(props: Any, a: int, b: int) -> tuple[str, float] | None:
    for g in TWO_Q:
        for pair in ((a, b), (b, a)):
            try:
                return g, float(props.gate_error(g, list(pair)))
            except Exception:
                continue
    return None


def _device_medians(props: Any) -> dict[str, float]:
    n = len(props.qubits)
    med: dict[str, float] = {}
    for key in ("T1", "T2", "readout_error"):
        vals = []
        for q in range(n):
            try:
                vals.append(float(props.qubit_property(q, key)[0]))
            except Exception:
                pass
        if vals:
            med[key + ("_us" if key in ("T1", "T2") else "")] = statistics.median(vals) * (1e6 if key in ("T1", "T2") else 1.0)
    two = [float(g.parameters[0].value) for g in props.gates if g.gate in TWO_Q and g.parameters and g.parameters[0].name == "gate_error"]
    if two:
        med["gate_2q_error"] = statistics.median(two)
    one = [float(g.parameters[0].value) for g in props.gates if g.gate in ONE_Q and g.parameters and g.parameters[0].name == "gate_error"]
    if one:
        med["gate_1q_error"] = statistics.median(one)
    return med


def cmd_fetch(a: argparse.Namespace) -> int:
    svc = _service()
    out: dict[str, Any] = json.loads(CAL.read_text()) if CAL.exists() and not a.force else {}
    backends: dict[str, Any] = {}
    for key in run_keys():
        if key in out:
            continue
        run = load_run(key)
        bname = key.split("__")[0]
        if bname not in backends:
            backends[bname] = svc.backend(bname)
        when = dt.datetime.fromisoformat(run["submitted_at_utc"])
        props = backends[bname].properties(datetime=when)
        i = deepest_index(run)
        qubits, edges = circuit_qubits_edges(load_circuits(key)[i])
        out[key] = {"backend": bname, "tier": run["plan"]["tier"], "route": route_of(run["plan"]), "submitted_at_utc": when.isoformat(),
                    "calibration_last_update": props.last_update_date.isoformat(), "qubits": qubits, "edges": [list(e) for e in edges],
                    "measured": {str(c): q for c, q in enumerate(run["circuits"][i]["measured_qubits"]) if q is not None},
                    "per_qubit": {str(q): _qubit_record(props, q) for q in qubits},
                    "per_edge": {f"{x}-{y}": dict(zip(("gate", "error"), _edge_error(props, x, y) or ("?", None))) for x, y in edges},
                    "device_median": _device_medians(props)}
        print(f"{key}: calibration of {props.last_update_date} for job at {when}; qubits {qubits}", flush=True)
    A.mkdir(parents=True, exist_ok=True)
    CAL.write_text(json.dumps(out, indent=2) + "\n")
    (A / "calibration.md").write_text(render_calibration(out))
    return 0


def render_calibration(cal: dict[str, Any]) -> str:
    lines = ["# Same-day calibration of the qubits used", "",
             "Calibration snapshot in force at submission (IBM `backend.properties(datetime=...)`). Used-qubit values are means over",
             "the qubits/edges of the deepest circuit; device values are medians over the whole processor at the same snapshot.", "",
             "| run | route | calibration | readout err used / device | 2q err used (max) / device | T1 us used / device | T2 us used / device | 1q err used / device |",
             "|---|---|---|---|---|---|---|---|"]
    for key, r in cal.items():
        pq = r["per_qubit"]; dm = r["device_median"]
        def mean(k: str) -> float:
            v = [x[k] for x in pq.values() if x.get(k) is not None]
            return float(np.mean(v)) if v else float("nan")
        e2 = [e["error"] for e in r["per_edge"].values() if e.get("error") is not None]
        lines.append(f"| {key} | {r['route']} | {r['calibration_last_update'][:16]} | {mean('readout_error'):.4f} / {dm.get('readout_error', float('nan')):.4f} "
                     f"| {np.mean(e2) if e2 else float('nan'):.4f} ({max(e2) if e2 else float('nan'):.4f}) / {dm.get('gate_2q_error', float('nan')):.4f} "
                     f"| {mean('T1_us'):.0f} / {dm.get('T1_us', float('nan')):.0f} | {mean('T2_us'):.0f} / {dm.get('T2_us', float('nan')):.0f} "
                     f"| {mean('gate_1q_error'):.5f} / {dm.get('gate_1q_error', float('nan')):.5f} |")
    lines += ["", "## Per-qubit values", ""]
    for key, r in cal.items():
        lines.append(f"### {key}")
        lines.append("")
        lines.append("| qubit | T1 us | T2 us | readout err | P(1|0) | P(0|1) | 1q err |")
        lines.append("|---|---|---|---|---|---|---|")
        for q, x in r["per_qubit"].items():
            f = lambda k, p=4: ("" if x.get(k) is None else f"{x[k]:.{p}f}")  # noqa: E731
            lines.append(f"| {q} | {f('T1_us', 0)} | {f('T2_us', 0)} | {f('readout_error')} | {f('prob_meas1_prep0')} | {f('prob_meas0_prep1')} | {f('gate_1q_error', 5)} |")
        lines.append("")
        lines.append("edges: " + ", ".join(f"{e} {v['gate']} {v['error']:.4f}" for e, v in r["per_edge"].items() if v.get("error") is not None))
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# readout correction
# ---------------------------------------------------------------------------------------
def assignment_inverse(p10: float, p01: float) -> np.ndarray:
    """Inverse of M[measured, prepared] = [[1-p10, p01], [p10, 1-p01]] (p10 = P(read 1 | prep 0))."""
    m = np.array([[1.0 - p10, p01], [p10, 1.0 - p01]])
    return np.linalg.inv(m)


def corrected_weights(route: str, j: int, n_clbits: int, inv_per_clbit: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Weight vectors w_s, w_k over the 2**n_clbits bitstrings (index = integer value of the bitstring,
    bit i = clbit i) such that the readout-corrected per-time quantity is sum_b w_s[b] counts[b] / N and
    the corrected kept fraction is sum_b w_k[b] counts[b] / N. Clbits without an entry in
    inv_per_clbit are left uncorrected."""
    n = n_clbits
    idx = np.arange(2**n)
    bit = lambda i: (idx >> i) & 1  # noqa: E731
    if route == "post_selection":
        kept = np.ones(2**n, dtype=bool)
        for i in range(j):
            kept &= bit(i) == 0
        singlet = kept & (bit(j) == 0) & (bit(j + 1) == 0)
    else:
        kept = np.ones(2**n, dtype=bool)
        singlet = (bit(0) == 0) & (bit(1) == 0)
    ws, wk = singlet.astype(float), kept.astype(float)
    # q_corr = 1_S . (prod_i Minv_i) p  = ((prod_i Minv_i)^T 1_S) . p : apply Minv_i^T along axis i
    for i, minv in inv_per_clbit.items():
        for w in (ws, wk):
            t = w.reshape([2] * n)[...]  # axis order: reshape puts clbit n-1 first
            ax = n - 1 - i
            t = np.moveaxis(t, ax, -1)
            t = t @ minv  # w_new[meas] = sum_prep w[prep] Minv[prep, meas]  (= Minv^T w)
            t = np.moveaxis(t, -1, ax)
            w[:] = t.reshape(-1)
    return ws, wk


def _counts_vec(counts: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    keys = np.array([int(k, 2) for k in counts], dtype=np.int64)
    vals = np.array(list(counts.values()), dtype=float)
    return keys, vals


def cmd_readout(a: argparse.Namespace) -> int:
    cal = json.loads(CAL.read_text())
    rng = np.random.default_rng(0)
    out: dict[str, Any] = {}
    lines = ["# Readout correction from same-day calibration", "",
             "Tensor-product assignment-matrix inversion per measured qubit, calibration in force at submission; same decode and",
             "verdict as the raw analysis (V_fit > 3 sigma AND shape correlation with the Trotter-limited reference > 0.5).", "",
             "| run | route | steps | level raw -> corr | V_fit raw -> corr (sd) | corr raw -> corr | kept(t_max) raw -> corr | verdict raw -> corr |",
             "|---|---|---|---|---|---|---|---|"]
    for key in run_keys():
        if key not in cal:
            print(f"{key}: no calibration record, run `fetch` first"); continue
        run = load_run(key); plan = run["plan"]; route = route_of(plan)
        params = params_for(plan); cfgs = configs_for(plan, params)
        cfg = RouteConfig.for_grid(int(plan["n_steps"]), int(plan["grid_points"]))
        grid, times = cfg.grid(), cfg.times(params)
        thetas = np.linspace(0.0, 180.0, int(plan["n_theta"])); th = np.deg2rad(thetas)
        shots = int(plan["shots"]); f0 = min(float(f) for f in plan["folds"])
        pq = cal[key]["per_qubit"]
        q_raw, k_raw = quantities(run, list(thetas), cfgs, grid, f0)
        q_cor, k_cor = np.zeros_like(q_raw), np.zeros_like(k_raw)
        boot = np.zeros((a.n_boot, *q_raw.shape))
        weights: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
        for r in run["circuits"]:
            if abs(float(r["fold"]) - f0) > 1e-9:
                continue
            j, mq = r["grid_index"], r["measured_qubits"]
            sig = (j, tuple(mq))
            if sig not in weights:
                inv = {c: assignment_inverse(pq[str(q)]["prob_meas1_prep0"], pq[str(q)]["prob_meas0_prep1"]) for c, q in enumerate(mq)
                       if pq.get(str(q), {}).get("prob_meas1_prep0") is not None}
                weights[sig] = corrected_weights(route, j, len(mq), inv)
            ws, wk = weights[sig]
            bits, vals = _counts_vec(r["counts"])
            ix = (int(np.argmin(np.abs(thetas - r["theta_deg"]))), cfgs.index(r["config"]), grid.index(j))
            q_cor[ix], k_cor[ix] = ws[bits] @ vals / shots, wk[bits] @ vals / shots
            # bootstrap: multinomial resampling of the observed bitstrings, then the same linear correction
            boot[(slice(None), *ix)] = rng.multinomial(shots, vals / shots, size=a.n_boot) @ ws[bits] / shots
        curve = lambda q: yields(route, params, times, q).mean(axis=-1)  # noqa: E731
        phi_raw, phi_cor = curve(q_raw), curve(q_cor)
        ideal = np.array([ideal_yield(route, params, float(t), cfg, cfgs) for t in th])
        exact = np.array([singlet_yield(params, float(t)).phi_S for t in th])
        sd_cor = float(np.std([visibility_fit(th, c) for c in curve(boot)]))
        b_raw = rng.binomial(shots, np.clip(q_raw, 0, 1), size=(a.n_boot, *q_raw.shape)) / shots
        sd_raw = float(np.std([visibility_fit(th, c) for c in curve(b_raw)]))
        vf_raw, vf_cor = visibility_fit(th, phi_raw), visibility_fit(th, phi_cor)
        c_raw, c_cor = (float(np.corrcoef(phi, ideal)[0, 1]) for phi in (phi_raw, phi_cor))
        v_raw, v_cor = bool(vf_raw > 3 * sd_raw and c_raw > 0.5), bool(vf_cor > 3 * sd_cor and c_cor > 0.5)
        kr, kc = float(k_raw[:, :, -1].mean()), float(k_cor[:, :, -1].mean())
        deepest = run["circuits"][deepest_index(run)]["measured_qubits"]
        out[key] = {"route": route, "n_steps": int(plan["n_steps"]), "theta_deg": thetas.tolist(), "phi_raw": phi_raw.tolist(), "phi_corrected": phi_cor.tolist(),
                    "phi_ideal": ideal.tolist(), "phi_exact": exact.tolist(), "level_raw": float(phi_raw.mean()), "level_corrected": float(phi_cor.mean()),
                    "V_fit_raw": vf_raw, "V_fit_corrected": vf_cor, "sd_Vfit_raw": sd_raw, "sd_Vfit_corrected": sd_cor,
                    "shape_corr_raw": c_raw, "shape_corr_corrected": c_cor, "kept_tmax_raw": kr, "kept_tmax_corrected": kc,
                    "pass_raw": v_raw, "pass_corrected": v_cor, "readout_errors_used": {str(c): pq[str(q)]["readout_error"] for c, q in enumerate(deepest) if q is not None}}
        lines.append(f"| {key} | {route} | {plan['n_steps']} | {phi_raw.mean():.3f} -> {phi_cor.mean():.3f} | {vf_raw:.4f} -> {vf_cor:.4f} ({sd_cor:.4f}) "
                     f"| {c_raw:+.2f} -> {c_cor:+.2f} | {kr:.4f} -> {kc:.4f} | {'PASS' if v_raw else 'FAIL'} -> {'PASS' if v_cor else 'FAIL'} |")
        print(lines[-1], flush=True)
    A.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    (A / "readout_corrected.md").write_text("\n".join(lines) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--force", action="store_true")
    r = sub.add_parser("readout"); r.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args(argv)
    return {"fetch": cmd_fetch, "readout": cmd_readout}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
