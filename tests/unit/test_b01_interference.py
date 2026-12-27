"""Check the generated intervention against analytic two-class gradients."""
from importlib.util import module_from_spec, spec_from_file_location
from math import exp
from pathlib import Path

import pytest
import torch


def test_parameter_overlap_separates_interference_from_competition():
    script = Path(__file__).resolve().parents[2] / "experiments/scripts/b01_interference.py"
    spec = spec_from_file_location("b01_interference", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    state = torch.get_rng_state()
    results = module.run()
    assert results == module.run() and torch.equal(state, torch.get_rng_state())
    shared, disjoint = results["shared"], results["disjoint"]
    assert shared["before"] == disjoint["before"]
    assert disjoint["before"]["new_all"] == 0
    assert disjoint["after"] == {**disjoint["before"], "new_all": 1.}
    assert shared["new_loss_change"] == disjoint["new_loss_change"] < 0
    assert shared["after"]["new_all"] == disjoint["after"]["new_all"] == 1
    assert disjoint["gradient_dot"] == disjoint["gradient_cosine"] == 0
    assert disjoint["old_parameter_change"] == disjoint["old_loss_change"] == 0
    assert disjoint["after"]["old_only"] == 1
    assert disjoint["after"]["old_all"] == .5
    new_grad = 2 / (1 + exp(-2))
    assert shared["old_parameter_change"] == pytest.approx(-new_grad)
    assert shared["gradient_dot"] == pytest.approx(-new_grad / (1 + exp(1)))
    assert shared["gradient_cosine"] == pytest.approx(-1)
    assert shared["old_loss_change"] > 0
    assert shared["after"]["old_only"] == shared["after"]["old_all"] == 0
    for row in (shared["after"], disjoint["after"]):
        assert row["old_to_new"] == .5
        assert row["within_errors"] + row["competition_errors"] == 4 * (1 - row["old_all"])
