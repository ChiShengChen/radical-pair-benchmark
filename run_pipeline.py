"""Re-run the simulation stages in order. Hardware is never touched from here.

    python run_pipeline.py                  # stages 1-4, 6, the hardware scores and the figures
    python run_pipeline.py --phases 1 2     # a subset
    python run_pipeline.py --quick          # small sweeps; overwrites results/ with coarse numbers
    python run_pipeline.py --status         # verdicts of the stored results

A stage runs only if the stage it depends on has passed. Phase 4 (device noise models with error mitigation)
does not pass: it demands a clear improvement for every route and method, and most are within noise. That is
the finding reported in the paper, not a defect of the run.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from rpbench.results import load_verifier, phase_passed  # noqa: E402

PHASES: dict[int, tuple[str, str]] = {
    1: ("exact ground truth", "rpbench.classical.run_phase1"),
    2: ("circuits and recombination routes", "rpbench.circuits.run_phase2"),
    3: ("score against fidelity under noise", "rpbench.benchmarks.run_phase3"),
    4: ("device noise models and error mitigation", "rpbench.benchmarks.run_phase4"),
    5: ("score the stored hardware runs", "rpbench.hardware.score"),
    6: ("scaling to 12 qubits", "rpbench.benchmarks.run_phase6"),
    7: ("figures and tables", "rpbench.figures.make_figures"),
}
PREREQ = {2: 1, 3: 2, 4: 2, 6: 2, 7: 1}


def status() -> None:
    for n, (title, _) in PHASES.items():
        v = load_verifier(n)
        state = "-" if n == 7 else "not run" if v is None else "PASS" if v.passed else f"FAIL ({len(v.blockers)} checks)"
        print(f"phase {n} {title:45s} {state}")


def run_phase(n: int, quick: bool) -> bool:
    title, module = PHASES[n]
    pre = PREREQ.get(n)
    if pre is not None and not phase_passed(pre):
        print(f"phase {n} skipped: phase {pre} has not passed")
        return False
    print(f"=== phase {n}: {title} ===", flush=True)
    rc = subprocess.call([sys.executable, "-m", module, *(["--quick"] if quick and n in (2, 3, 4, 6) else [])])
    return rc == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", nargs="*", type=int, choices=list(PHASES), default=list(PHASES))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        status()
        return 0
    ok = [run_phase(n, a.quick) for n in a.phases]
    status()
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
