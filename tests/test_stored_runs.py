"""The stored measurement counts give the published scores, and the data files are complete."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rpbench.hardware import dataset
from rpbench.hardware.dataset import load_circuits, load_run, measured_qubits, run_keys, save_run
from rpbench.hardware.score import P5, compare, score_all, score_run

PAPER = {  # level, V_fit, sd, shape correlation, verdict as printed in the paper
    "ibm_kingston__minimal_raw": (0.846, 0.063, 0.003, 0.98, True),
    "ibm_fez__minimal": (0.740, 0.051, 0.004, -0.67, False),
    "ibm_fez__fez_avoid23": (0.770, 0.032, 0.004, 0.89, True),
    "ibm_kingston__route1_idle": (0.686, 0.109, 0.003, -0.66, False),
    "ibm_kingston__route3_dd_8": (0.769, 0.073, 0.013, 0.69, True),
    "ibm_marrakesh__marrakesh6": (0.669, 0.114, 0.004, 0.97, True),
}


def test_sixteen_complete_runs() -> None:
    keys = run_keys()
    assert len(keys) == 16
    for k in keys:
        run = load_run(k); p = run["plan"]
        n = p["n_theta"] * 4 * (p["grid_points"] + 1) * len(p["folds"])
        assert len(run["circuits"]) == n, k
        assert all(sum(r["counts"].values()) == p["shots"] for r in run["circuits"]), k


@pytest.mark.parametrize("key", sorted(PAPER))
def test_scores_match_the_paper(key: str) -> None:
    level, v, sd, corr, verdict = PAPER[key]
    r = score_run(load_run(key))
    assert abs(r["phi_level_raw"] - level) < 6e-4
    assert abs(r["V_fit_raw"] - v) < 6e-4 and abs(r["sd_Vfit_raw"] - sd) < 6e-4
    assert abs(r["shape_corr_raw"] - corr) < 6e-3
    assert r["benchmark_pass"] is verdict


def test_all_scores_match_the_committed_results() -> None:
    assert compare(score_all()[1], json.loads((P5 / "metrics.json").read_text()), tol=1e-7) == []


def test_circuits_file_matches_the_records() -> None:
    run, circs = load_run("ibm_marrakesh__marrakesh6"), load_circuits("ibm_marrakesh__marrakesh6")
    assert len(circs) == len(run["circuits"])
    for r, qc in zip(run["circuits"], circs):
        assert measured_qubits(qc) == r["measured_qubits"] and int(qc.count_ops().get("cz", 0)) == r["cz"]


def test_a_new_run_can_be_stored_and_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round trip of the data format with noise-free counts from a simulator: the benchmark must pass."""
    from qiskit_aer import AerSimulator
    from rpbench.circuits.routes import RouteConfig, route1_circuits
    from rpbench.hardware.run_hardware import TIERS, params_for
    monkeypatch.setattr(dataset, "DATA", tmp_path)
    plan = {**TIERS["minimal_raw"], "tier": "demo", "backends": ["simulator"], "n_theta": 5, "n_steps": 16, "shots": 400}
    params, cfg = params_for(plan), RouteConfig.for_grid(16, 4)
    tags, circs = [], []
    for th in np.linspace(0.0, 180.0, 5):
        for c in range(4):
            for j, qc in zip(cfg.grid(), route1_circuits(params, float(np.deg2rad(th)), cfg, c)):
                tags.append({"theta_deg": float(th), "config": c, "grid_index": j, "fold": 1}); circs.append(qc)
    res = AerSimulator(seed_simulator=1).run(circs, shots=400).result()
    save_run("simulator__demo", plan, [{**t, "counts": res.get_counts(i)} for i, t in enumerate(tags)])
    r = score_run(load_run("simulator__demo"), n_boot=50)
    assert r["benchmark_pass"] and abs(r["V_fit_raw"] - r["V_fit_ideal"]) < 0.03
