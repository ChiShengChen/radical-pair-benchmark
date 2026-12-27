"""From measured counts to yields: the per-time quantity each route integrates, and the yield itself."""
from __future__ import annotations

from typing import Any, cast, get_args

import numpy as np

from rpbench.circuits.routes import Route, route1_yield_from_grid, route3_yield_from_grid


def bit(key: str, i: int) -> int:
    return int(key[len(key) - 1 - i])


def p_singlet(counts: dict[str, int]) -> float:
    tot = sum(counts.values())
    return sum(v for k, v in counts.items() if bit(k, 0) == 0 and bit(k, 1) == 0) / tot


def route_of(plan: dict[str, Any]) -> Route:
    r = str(plan.get("route", "haberkorn"))
    if r not in get_args(Route):
        raise ValueError(f"unknown route {r!r} in plan")
    return cast(Route, r)


def per_time_quantity(route: str, counts: dict[str, int], j: int) -> tuple[float, float]:
    """(quantity integrated by the route's kernel at grid index j, kept fraction).
    route 1: p_S; route 3: Tr[P_S rho~] = kept-and-singlet / total, with the ancilla bits 0..j-1 all 0."""
    tot = sum(counts.values())
    if route == "post_selection":
        surv = {k: v for k, v in counts.items() if all(bit(k, i) == 0 for i in range(j))}
        n_s = sum(v for k, v in surv.items() if bit(k, j) == 0 and bit(k, j + 1) == 0)
        return n_s / tot, sum(surv.values()) / tot
    return p_singlet(counts), 1.0


def yield_from_grid(route: str, params: Any, times: np.ndarray, q: np.ndarray) -> float:
    return route3_yield_from_grid(params, times, q) if route == "post_selection" else route1_yield_from_grid(params, times, q)


def yields(route: str, params: Any, times: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Yield for every leading index of q[..., grid]."""
    flat = q.reshape(-1, q.shape[-1])
    return np.array([yield_from_grid(route, params, times, x) for x in flat]).reshape(q.shape[:-1])


def quantities(run: dict[str, Any], thetas_deg: list[float], configs: list[int], grid: list[int], fold: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-time quantity and kept fraction, both of shape (theta, config, grid), for one noise scale of a stored run."""
    route = route_of(run["plan"])
    q = np.full((len(thetas_deg), len(configs), len(grid)), np.nan)
    kept = np.full_like(q, np.nan)
    for r in run["circuits"]:
        if abs(float(r["fold"]) - fold) > 1e-9:
            continue
        i = int(np.argmin(np.abs(np.array(thetas_deg) - r["theta_deg"])))
        ix = (i, configs.index(r["config"]), grid.index(r["grid_index"]))
        q[ix], kept[ix] = per_time_quantity(route, r["counts"], r["grid_index"])
    if np.isnan(q).any():
        raise ValueError(f"{run.get('run')}: {int(np.isnan(q).sum())} of {q.size} circuits are missing at fold {fold:g}")
    return q, kept
