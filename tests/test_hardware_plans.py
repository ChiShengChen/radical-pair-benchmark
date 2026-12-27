"""Hardware tiers build consistent plans: the 8-qubit tiers use the scaled model and sampled configurations."""
from __future__ import annotations

import pytest

from rpbench.hardware.run_hardware import TIERS, build_plan, configs_for, main, params_for


def test_default_tier_uses_base_model() -> None:
    p = params_for(TIERS["minimal_raw"])
    assert p.n_nuclei == 2 and len(configs_for(TIERS["minimal_raw"], p)) == 4


def test_8q_tier_uses_scaled_model_and_sampled_configs() -> None:
    t = TIERS["route1_8q"]
    p = params_for(t)
    assert p.n_nuclei == 6 and p.k_S == params_for(TIERS["minimal_raw"]).k_S
    cfgs = configs_for(t, p)
    assert len(cfgs) == 4 and len(set(cfgs)) == 4 and all(0 <= c < 64 for c in cfgs)
    plan = build_plan("route1_8q")
    assert plan["circuits_per_backend"] == 6 * 4 * 5 and plan["n_steps"] == 16
    assert build_plan("route1_8q_8steps")["max_two_qubit_gates_unfolded"] < plan["max_two_qubit_gates_unfolded"]


def test_submit_needs_confirmation(capsys: pytest.CaptureFixture[str]) -> None:
    """Without --confirm nothing reaches the IBM client, so no credentials are needed and no QPU time is spent."""
    assert main(["submit", "--tier", "minimal_raw"]) == 1
    assert "Nothing submitted" in capsys.readouterr().out
