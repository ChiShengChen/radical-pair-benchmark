"""Result packs: what a stage ran with, its deterministic checks, and its numbers.

Every stage writes ``results/phase<N>/`` containing
  plan.json        inputs, seeds, package versions (written when you run the stage yourself)
  verifier.json    one Check per assertion, with the measured number and its threshold
  metrics.json     headline numbers
  summary.md       a readable rendering of all three (written when you run the stage yourself)
plus the raw arrays in HDF5.

A stage counts as passed when every check of severity ``blocker`` passes; ``warning`` checks are
reported but do not change the verdict.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "results"
DATA_ROOT = REPO_ROOT / "data"


def _package_versions() -> dict[str, str]:
    out: dict[str, str] = {"python": sys.version.split()[0]}
    for mod in ("numpy", "scipy", "qiskit", "qiskit_aer", "qiskit_ibm_runtime", "qutip"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "missing"
    return out


class RunPlan(BaseModel):
    """What a stage intends to do, fixed before it runs."""
    phase: int
    title: str
    hamiltonian: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    environment: dict[str, str] = Field(default_factory=_package_versions)


class Check(BaseModel):
    """One deterministic assertion. ``measured`` and ``threshold`` are recorded so a
    reader can argue with the verdict."""
    name: str
    passed: bool
    measured: float | None = None
    threshold: float | None = None
    comparison: Literal["<", "<=", ">", ">=", "==", "bool"] = "<"
    detail: str = ""
    severity: Literal["blocker", "warning"] = "blocker"

    def __str__(self) -> str:
        flag = "PASS" if self.passed else ("FAIL" if self.severity == "blocker" else "WARN")
        num = ""
        if self.measured is not None and self.threshold is not None:
            num = f" ({self.measured:.3e} {self.comparison} {self.threshold:.3e})"
        return f"[{flag}] {self.name}{num}: {self.detail}"


class VerifierResult(BaseModel):
    phase: int
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "blocker")

    @property
    def blockers(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "blocker"]

    def render(self) -> str:
        lines = [str(c) for c in self.checks]
        lines.append(f"=> phase {self.phase}: {'PASS' if self.passed else 'FAIL'}")
        return "\n".join(lines)


class ResultPack(BaseModel):
    plan: RunPlan
    verifier: VerifierResult | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @property
    def directory(self) -> Path:
        return RESULTS_ROOT / f"phase{self.plan.phase}"

    def log(self, event: str, **data: Any) -> None:
        print(f"[phase {self.plan.phase}] {event} " + " ".join(f"{k}={v}" for k, v in data.items()), flush=True)

    def add_artifact(self, key: str, path: Path) -> None:
        self.artifacts[key] = str(path.relative_to(REPO_ROOT)) if path.is_absolute() else str(path)

    def write(self) -> Path:
        d = self.directory
        d.mkdir(parents=True, exist_ok=True)
        (d / "plan.json").write_text(self.plan.model_dump_json(indent=2) + "\n")
        if self.verifier is not None:
            (d / "verifier.json").write_text(self.verifier.model_dump_json(indent=2) + "\n")
        (d / "metrics.json").write_text(json.dumps(self.metrics, indent=2, default=json_default) + "\n")
        (d / "summary.md").write_text(self.render_summary())
        return d

    def render_summary(self) -> str:
        p = self.plan
        out = [f"# Phase {p.phase}: {p.title}", "", f"- created: {p.created_at}", f"- hamiltonian: `{p.hamiltonian}`",
               f"- environment: {p.environment}", ""]
        if p.inputs:
            out += ["## Inputs", "```json", json.dumps(p.inputs, indent=2, default=json_default), "```", ""]
        if self.metrics:
            out += ["## Metrics", "```json", json.dumps(self.metrics, indent=2, default=json_default), "```", ""]
        if self.verifier is not None:
            out += ["## Checks", "```", self.verifier.render(), "```", ""]
        if self.artifacts:
            out += ["## Artifacts"] + [f"- {k}: `{v}`" for k, v in self.artifacts.items()] + [""]
        if self.notes:
            out += ["## Notes"] + [f"- {n}" for n in self.notes] + [""]
        return "\n".join(out)


def json_default(o: Any) -> Any:
    import numpy as np
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_verifier(phase: int) -> VerifierResult | None:
    p = RESULTS_ROOT / f"phase{phase}" / "verifier.json"
    if not p.exists():
        return None
    return VerifierResult.model_validate_json(p.read_text())


def phase_passed(phase: int) -> bool:
    v = load_verifier(phase)
    return v is not None and v.passed
