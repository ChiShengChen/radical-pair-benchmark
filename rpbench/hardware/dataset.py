"""The stored hardware runs: measured counts, submitted circuits, and everything needed to score them.

    data/hardware/<backend>__<tier>.json.gz          plan, job ids, and one record per circuit
    data/hardware/circuits/<backend>__<tier>.qpy.gz  the transpiled circuits, in the same order

One record per circuit:

    theta_deg, config, grid_index, fold    which point of the benchmark this circuit is
    job_id, index_in_job                   where it ran
    measured_qubits                        physical qubit read into each classical bit (bit 0 first)
    cz, depth                              size of the transpiled circuit
    counts                                 {bitstring: shots}, Qiskit order (bit 0 is the last character)

Counts from any device or simulator can be stored in this format with `save_run` and scored with
`python -m rpbench.hardware.score --run <key>`; the circuits file is optional.
"""
from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from typing import Any

from rpbench.results import DATA_ROOT

DATA = DATA_ROOT / "hardware"
CIRCUITS = DATA / "circuits"
PLAN_KEYS = ("tier", "route", "backends", "n_theta", "grid_points", "folds", "shots", "n_steps", "measure_every",
             "layout", "avoid_qubits", "idle_us_per_check", "dd", "n_nuclei", "sample_configs")


# The runs of the paper, in the order in which they were analysed. The bootstrap streams of some analyses run
# through all runs, so this order is what makes the published error bars reproducible to the last digit.
PAPER_RUNS = ("ibm_fez__minimal", "ibm_kingston__minimal", "ibm_kingston__zne_partial", "ibm_fez__fez_avoid23", "ibm_kingston__minimal_raw",
              "ibm_kingston__route3_raw", "ibm_kingston__route1_idle", "ibm_kingston__route1_r3layout", "ibm_kingston__route3_rerun",
              "ibm_kingston__route1_idle_dd", "ibm_kingston__route3_dd", "ibm_kingston__route3_dd_8", "ibm_kingston__minimal_raw_r2",
              "ibm_kingston__route3_dd_8_r2", "ibm_kingston__route3_dd_8_r3", "ibm_marrakesh__marrakesh6")


def run_keys() -> list[str]:
    """All stored runs as '<backend>__<tier>': the runs of the paper first, then any others."""
    found = {p.name.removesuffix(".json.gz") for p in DATA.glob("*__*.json.gz")}
    return [k for k in PAPER_RUNS if k in found] + sorted(found - set(PAPER_RUNS))


def load_run(key: str) -> dict[str, Any]:
    p = DATA / f"{key}.json.gz"
    if not p.exists():
        raise FileNotFoundError(f"no stored run {key!r}; available: {', '.join(run_keys())}")
    with gzip.open(p, "rt") as fh:
        return json.load(fh)


def load_circuits(key: str) -> list[Any]:
    """The submitted (device-transpiled) circuits, in the order of load_run(key)['circuits']."""
    from qiskit import qpy
    with gzip.open(CIRCUITS / f"{key}.qpy.gz", "rb") as fh:
        return qpy.load(io.BytesIO(fh.read()))


def measured_qubits(qc: Any) -> list[int | None]:
    """Physical qubit measured into each classical bit (None if this circuit never writes the bit)."""
    out: dict[int, int] = {}
    for inst in qc.data:
        if inst.operation.name == "measure":
            for q, c in zip(inst.qubits, inst.clbits):
                out[qc.find_bit(c).index] = qc.find_bit(q).index
    return [out.get(i) for i in range(qc.num_clbits)]


def _write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh, gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as gz:
        gz.write(data)


def save_run(key: str, plan: dict[str, Any], records: list[dict[str, Any]], circuits: list[Any] | None = None,
             submitted_at_utc: str | None = None, jobs: list[dict[str, Any]] | None = None) -> Path:
    """Store a run. `records` need theta_deg, config, grid_index, fold and counts; with `circuits` the
    structural fields (measured_qubits, cz, depth) are filled in and the circuits are stored too."""
    recs = [dict(r) for r in records]
    if circuits is not None:
        for r, qc in zip(recs, circuits, strict=True):
            r.update(measured_qubits=measured_qubits(qc), cz=int(qc.count_ops().get("cz", 0)), depth=qc.depth())
    out = {"run": key, "plan": {k: plan[k] for k in PLAN_KEYS if k in plan}, "submitted_at_utc": submitted_at_utc,
           "jobs": jobs or [], "circuits": recs}
    path = DATA / f"{key}.json.gz"
    _write_gz(path, (json.dumps(out, separators=(",", ":")) + "\n").encode())
    if circuits is not None:
        from qiskit import qpy
        buf = io.BytesIO(); qpy.dump(circuits, buf)
        _write_gz(CIRCUITS / f"{key}.qpy.gz", buf.getvalue())
    return path
