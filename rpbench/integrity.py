"""All deterministic checks of the simulation side, evaluated on the stored results.

    python -m rpbench.integrity [phase1 phase2 phase3 phase4]

phase1 re-solves the model with independent methods; the others verify results/phase<N>/*.h5.
"""
from __future__ import annotations

import sys
from collections.abc import Callable

from rpbench.benchmarks.integrity import check_v_survives_fidelity_loss
from rpbench.circuits.integrity import check_trotter_convergence
from rpbench.classical.integrity import check_rp_exact_solution
from rpbench.mitigation.integrity import check_mitigation_improves_v
from rpbench.results import Check, VerifierResult

REGISTRY: dict[str, Callable[[], list[Check]]] = {
    "phase1": lambda: check_rp_exact_solution(),
    "phase2": lambda: check_trotter_convergence(),
    "phase3": lambda: check_v_survives_fidelity_loss(),
    "phase4": lambda: check_mitigation_improves_v(),
}


def main() -> int:
    ok = True
    for name in sys.argv[1:] or list(REGISTRY):
        v = VerifierResult(phase=int(name.removeprefix("phase")), checks=REGISTRY[name]())
        print(v.render())
        ok &= v.passed
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
