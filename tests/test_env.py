"""Environment, imports and the default parameters."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_python_version() -> None:
    assert sys.version_info >= (3, 11), sys.version


@pytest.mark.parametrize("mod", ["qiskit", "qiskit_aer", "qiskit_ibm_runtime", "qutip",
                                 "numpy", "scipy", "matplotlib", "h5py", "yaml", "pydantic"])
def test_imports(mod: str) -> None:
    importlib.import_module(mod)


def test_qiskit_major_version() -> None:
    import qiskit
    assert int(qiskit.__version__.split(".")[0]) >= 1


def test_requirements_lock_pins_core() -> None:
    lock = (ROOT / "requirements.lock").read_text()
    for pkg in ("qiskit-ibm-runtime==", "qutip==", "numpy==", "scipy=="):
        assert pkg in lock, pkg


def test_params_load_and_units() -> None:
    from rpbench.params import default_params
    p = default_params()
    assert p.n_spins == 4
    assert p.field.theta.n >= 15
    assert abs(p.omega[0] - p.gamma_e * p.field.B_mT) < 1e-12
