"""Raw-data storage. Every sweep result is written to HDF5 with its parameters and
provenance so that anyone can redraw every figure from the file alone."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from rpbench.params import RadicalPairParams


def write_group(g: h5py.Group, data: dict[str, Any]) -> None:
    for k, v in data.items():
        if isinstance(v, dict):
            write_group(g.require_group(k), v)
        elif isinstance(v, (str, bytes)):
            g.attrs[k] = v
        elif isinstance(v, (int, float, bool, np.integer, np.floating)):
            g.attrs[k] = v
        elif v is None:
            g.attrs[k] = "None"
        else:
            arr = np.asarray(v)
            if k in g:
                del g[k]
            g.create_dataset(k, data=arr)


def save_results(path: Path, params: RadicalPairParams, data: dict[str, Any], meta: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as fh:
        fh.attrs["params_yaml"] = json.dumps(params.model_dump())
        if meta:
            fh.attrs["meta"] = json.dumps(meta, default=str)
        write_group(fh, data)
    return path


def read_group(g: h5py.Group) -> dict[str, Any]:
    out: dict[str, Any] = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in g.attrs.items()}
    for k, v in g.items():
        out[k] = read_group(v) if isinstance(v, h5py.Group) else v[()]
    return out


def load_results(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as fh:
        return read_group(fh)
