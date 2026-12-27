"""Typed physical parameters for the radical-pair model.

Units
-----
All couplings (Zeeman field, hyperfine tensors, J, D) are given in mT and converted to
angular frequency in rad/us via gamma_e. Recombination rates are given in 1/us. Time is
in us throughout the code base.

The Hamiltonian implemented everywhere (classical solver and circuits) is

    H = sum_e  omega_e * (n(theta) . S_e)                      Zeeman, field direction n(theta)
      + sum_i  S_{e(i)} . A_i . I_i                             anisotropic hyperfine (diagonal tensor)
      + J  (S1 . S2)                                            exchange
      + D  (3 S1z S2z - S1 . S2)                                dipolar, axis z

with omega_e = gamma_e (1 + g_shift_e) B. The field lies in the xz plane of the
hyperfine principal-axis frame, n(theta) = (sin theta, 0, cos theta).

The hyperfine coupling is a *tensor*, stored as its three principal values. A scalar
(isotropic) coupling gives no dependence on the field angle: Phi_S(theta) would be flat and
V = 0 by construction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

GAMMA_E_RAD_PER_US_PER_MT = 176.0859627  # |gamma_e| = 1.760859627e11 rad s^-1 T^-1

class ThetaScan(BaseModel):
    start_deg: float = 0.0
    stop_deg: float = 180.0
    n: int = Field(default=19, ge=15, description="at least 15 points")

    def values_rad(self) -> np.ndarray:
        return np.deg2rad(np.linspace(self.start_deg, self.stop_deg, self.n))

    def values_deg(self) -> np.ndarray:
        return np.linspace(self.start_deg, self.stop_deg, self.n)


class FieldSpec(BaseModel):
    B_mT: float = Field(ge=0.0)
    theta: ThetaScan = ThetaScan()


class ElectronSpec(BaseModel):
    name: str
    g_shift: float = 0.0


class NucleusSpec(BaseModel):
    name: str
    electron: int = Field(default=0, ge=0, le=1, description="index of the electron it couples to")
    spin: float = 0.5
    A_mT: tuple[float, float, float]
    source: str = ""

    @field_validator("spin")
    @classmethod
    def _spin_half_only(cls, v: float) -> float:
        if v != 0.5:
            raise ValueError("only spin-1/2 nuclei are supported by the qubit encoding")
        return v


class RecombinationSpec(BaseModel):
    k_S_per_us: float = Field(gt=0.0)
    k_T_per_us: float = Field(gt=0.0)


class RadicalPairParams(BaseModel):
    name: str
    description: str = ""
    field: FieldSpec
    electrons: list[ElectronSpec]
    nuclei: list[NucleusSpec]
    exchange_J_mT: float = 0.0
    dipolar_D_mT: float = 0.0
    recombination: RecombinationSpec
    gamma_e: float = GAMMA_E_RAD_PER_US_PER_MT

    @model_validator(mode="after")
    def _two_electrons(self) -> "RadicalPairParams":
        if len(self.electrons) != 2:
            raise ValueError("a radical pair has exactly two electron spins")
        for nuc in self.nuclei:
            if nuc.electron >= 2:
                raise ValueError(f"nucleus {nuc.name} couples to electron {nuc.electron}; must be 0 or 1")
        return self

    # ---- derived quantities in rad/us ---------------------------------------------
    @property
    def n_nuclei(self) -> int:
        return len(self.nuclei)

    @property
    def n_spins(self) -> int:
        return 2 + self.n_nuclei

    @property
    def omega(self) -> tuple[float, float]:
        return tuple(self.gamma_e * (1.0 + e.g_shift) * self.field.B_mT for e in self.electrons)  # type: ignore[return-value]

    @property
    def hyperfine_rad_per_us(self) -> list[np.ndarray]:
        return [self.gamma_e * np.asarray(nuc.A_mT, dtype=float) for nuc in self.nuclei]

    @property
    def J(self) -> float:
        return self.gamma_e * self.exchange_J_mT

    @property
    def D(self) -> float:
        return self.gamma_e * self.dipolar_D_mT

    @property
    def k_S(self) -> float:
        return self.recombination.k_S_per_us

    @property
    def k_T(self) -> float:
        return self.recombination.k_T_per_us

    @property
    def k_mean(self) -> float:
        return 0.5 * (self.k_S + self.k_T)

    @property
    def thetas(self) -> np.ndarray:
        return self.field.theta.values_rad()

    def with_nuclei(self, nuclei: list[NucleusSpec], name: str | None = None) -> "RadicalPairParams":
        data = self.model_dump()
        data["nuclei"] = [n.model_dump() for n in nuclei]
        data["name"] = name or f"{self.name}_n{len(nuclei)}"
        return RadicalPairParams.model_validate(data)

    def dump_yaml(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))


def load_params(path: str | Path) -> RadicalPairParams:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return RadicalPairParams.model_validate(raw)


HAMILTONIAN_DIR = Path(__file__).resolve().parent / "hamiltonians"


def default_hamiltonian_path() -> Path:
    return HAMILTONIAN_DIR / "benchmark_4q.yaml"


def default_params() -> RadicalPairParams:
    return load_params(default_hamiltonian_path())
