"""Readout correction from calibration: the weight-vector form equals the explicit tensor-product inversion."""
from __future__ import annotations

import numpy as np

from rpbench.hardware.calibration import assignment_inverse, corrected_weights


def _explicit(route: str, j: int, n: int, inv: dict[int, np.ndarray], p_meas: np.ndarray) -> tuple[float, float]:
    """Correct the full distribution bit by bit, then post-select, the slow way."""
    t = p_meas.reshape([2] * n)
    for i, minv in inv.items():
        ax = n - 1 - i
        t = np.moveaxis(np.tensordot(minv, np.moveaxis(t, ax, 0), axes=([1], [0])), 0, ax)
    p = t.reshape(-1)
    idx = np.arange(2**n)
    bit = lambda i: (idx >> i) & 1  # noqa: E731
    if route == "post_selection":
        kept = np.ones(2**n, bool)
        for i in range(j):
            kept &= bit(i) == 0
        singlet = kept & (bit(j) == 0) & (bit(j + 1) == 0)
    else:
        kept = np.ones(2**n, bool); singlet = (bit(0) == 0) & (bit(1) == 0)
    return float(p[singlet].sum()), float(p[kept].sum())


def test_assignment_inverse_is_inverse() -> None:
    minv = assignment_inverse(0.02, 0.05)
    m = np.array([[0.98, 0.05], [0.02, 0.95]])
    assert np.allclose(minv @ m, np.eye(2))


def test_weights_match_explicit_inversion_route1_and_route3() -> None:
    rng = np.random.default_rng(1)
    for route, j, n in (("haberkorn", 3, 2), ("post_selection", 2, 5), ("post_selection", 3, 5)):
        inv = {i: assignment_inverse(*rng.uniform(0.005, 0.05, 2)) for i in range(n) if i != 4}  # leave one clbit uncorrected
        p = rng.dirichlet(np.ones(2**n))
        ws, wk = corrected_weights(route, j, n, inv)
        qs, qk = _explicit(route, j, n, inv, p)
        assert np.isclose(ws @ p, qs, atol=1e-12)
        assert np.isclose(wk @ p, qk, atol=1e-12)


def test_identity_calibration_leaves_counts_unchanged() -> None:
    ws, wk = corrected_weights("post_selection", 2, 4, {i: np.eye(2) for i in range(4)})
    idx = np.arange(16)
    singlet = ((idx & 0b0011) == 0) & (((idx >> 2) & 1) == 0) & (((idx >> 3) & 1) == 0)
    assert np.array_equal(ws, singlet.astype(float))
    assert np.array_equal(wk, ((idx & 0b0011) == 0).astype(float))
